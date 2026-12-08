from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from formal_osla.test_runner import load_checkpoint
from analysis.counterfactoral_lr.replay_gate import _batch_inputs, _batch_counterfactual_inputs
from .common import CONDITIONS, GROUPS, VERSION, cell_path, checkpoint_path, history_labels, sha256, write_json


def gru_parts(model, x: torch.Tensor, h: torch.Tensor):
    """PyTorch r,z,n ordering; reset multiplies the recurrent candidate affine term."""
    ir, iz, inn = F.linear(x, model.core.weight_ih, model.core.bias_ih).chunk(3, -1)
    hr, hz, hnn = F.linear(h, model.core.weight_hh, model.core.bias_hh).chunk(3, -1)
    r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
    n = torch.tanh(inn + r * hnn)
    return (1-z)*n + z*h, torch.stack((r, z, n), dim=-2)


def extract_seed(seed: int, out: Path, resume: bool = False) -> list[dict]:
    torch.set_num_threads(1)
    cp = checkpoint_path(seed)
    cp_hash = sha256(cp)
    model, config, _ = load_checkpoint(cp, device=torch.device("cpu"))
    if model.hidden_size != 16 or model.input_size != 7 or model.dropout_rate != 0:
        raise ValueError(f"unexpected main model configuration: {cp}")
    if config.environment.round_feedback_trials != 120:
        raise ValueError("round length changed")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    audits = []
    for group in GROUPS:
        target = out / "extracted" / f"seed_{seed}" / f"{group}.npz"
        audit_path = target.with_suffix(".json")
        source = cell_path(seed, group)
        hashes = {"checkpoint": cp_hash, "trials": sha256(source / "trials.csv"),
                  "hidden": sha256(source / "hidden.npz")}
        if resume and target.exists() and audit_path.exists():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            if audit["source_hashes"] != hashes or audit["version"] != VERSION or audit["output_sha256"] != sha256(target):
                raise RuntimeError(f"resume provenance mismatch: {target}")
            audits.append(audit)
            continue
        df = pd.read_csv(source / "trials.csv").sort_values(["episode_id", "trial_id"])
        with np.load(source / "hidden.npz") as data:
            hidden = data["hidden"].copy().astype(np.float32)
            action = data["actions"].copy().astype(np.float32)
            outcome = data["outcomes"].copy().astype(np.float32)
            reward = data["rewards"].copy().astype(np.float32)
        if hidden.shape != (200, 120, 16) or len(df) != 24000:
            raise ValueError(f"invalid cell dimensions: {source}")
        if df.duplicated(["episode_id", "trial_id"]).any():
            raise ValueError("duplicate state key")
        cue, true = CONDITIONS[group]
        assert np.allclose(df.cue_probability, cue) and np.allclose(df.true_probability, true)
        assert np.array_equal(df.trial_id.to_numpy().reshape(200,120), np.tile(np.arange(1,121),(200,1)))
        assert np.array_equal(df.action.to_numpy().reshape(200,120), action)
        assert np.array_equal(df.outcome.to_numpy().reshape(200,120), outcome)
        assert np.array_equal(reward, action*(2*outcome-1))
        assert np.isin(outcome, [0,1]).all() and np.isin(action,[0,1]).all()
        assert np.all(outcome.reshape(200,6,20).sum(-1) == round(true*20))
        totals = df.current_total_tokens.to_numpy().reshape(200,120)
        assert np.array_equal(totals, 100 + np.column_stack([np.zeros(200),np.cumsum(reward[:,:-1],axis=1)]))
        inputs = np.stack([_batch_inputs(df[df.trial_id.eq(t)].sort_values("episode_id"),
                           device=torch.device("cpu"),feedback_trials=120).numpy() for t in range(1,121)],axis=1)
        assert np.array_equal(inputs[:,1:,0],action[:,:-1])
        assert np.array_equal(inputs[:,1:,1],outcome[:,:-1])
        assert np.array_equal(inputs[:,1:,2],reward[:,:-1])
        h=torch.from_numpy(hidden)
        hcf=np.empty((200,119,2,16),np.float32)
        gates=np.empty((200,119,3,3,16),np.float32)  # input branch natural/win/loss, gate r/z/n
        cfinputs=np.empty((200,119,2,7),np.float32)
        errors=dict(natural_hidden=0., natural_branch_hidden=0., gate_rebuild=0.,
                    delta_identity=0., gate_delta_identity=0., actor_disk_probability=0.)
        with torch.no_grad():
            logits=model.actor(h).squeeze(-1)
            errors["actor_disk_probability"]=float(np.max(np.abs(torch.sigmoid(logits).numpy()-
                                                       df.choice_probability.to_numpy().reshape(200,120))))
            if errors["actor_disk_probability"] > 1e-6:
                raise RuntimeError("stored probabilities fail actor reproduction")
            for t in range(119):
                rows=df[df.trial_id.eq(t+2)].sort_values("episode_id")
                natural=torch.from_numpy(inputs[:,t+1].copy())
                xs=[natural]+[_batch_counterfactual_inputs(rows,device=torch.device("cpu"),
                          feedback_trials=120,outcome=y) for y in (1.,0.)]
                baseline=h[:,t].clone()
                branch_states=[]
                for branch,x in enumerate(xs):
                    nxt,ll,_=model.step(x,baseline)
                    manual,g=gru_parts(model,x,baseline)
                    err=float((nxt-manual).abs().max())
                    errors["gate_rebuild"]=max(errors["gate_rebuild"],err)
                    if not torch.allclose(manual,nxt,atol=1e-6,rtol=1e-5):
                        raise RuntimeError(f"GRU gate reconstruction failed {seed}/{group}/{t+1}")
                    delta=ll-logits[:,t]
                    dh=(nxt-baseline)@model.actor.weight[0]
                    r,z,n=g.unbind(-2)
                    from_gates=((1-z)*(n-baseline))@model.actor.weight[0]
                    errors["delta_identity"]=max(errors["delta_identity"],float((delta-dh).abs().max()))
                    errors["gate_delta_identity"]=max(errors["gate_delta_identity"],float((delta-from_gates).abs().max()))
                    if not torch.allclose(delta,dh,atol=1e-6,rtol=1e-5) or not torch.allclose(delta,from_gates,atol=1e-6,rtol=1e-5):
                        raise RuntimeError("delta logit identity failed")
                    gates[:,t,branch]=g.numpy()
                    if branch==0:
                        errors["natural_hidden"]=max(errors["natural_hidden"],float((nxt-h[:,t+1]).abs().max()))
                    else:
                        assert torch.equal(x[:,0],torch.from_numpy(action[:,t]))
                        expected_reward=action[:,t]*(1 if branch==1 else -1)
                        assert np.array_equal(x[:,2].numpy(),expected_reward)
                        assert torch.equal(x[:,4:],natural[:,4:])
                        expected_tokens=natural[:,3]+(x[:,2]-natural[:,2])/120
                        torch.testing.assert_close(x[:,3],expected_tokens,atol=1e-7,rtol=1e-6)
                        hcf[:,t,branch-1]=nxt.numpy()
                        cfinputs[:,t,branch-1]=x.numpy()
                        branch_states.append(nxt)
                selected=torch.where(torch.from_numpy(outcome[:,t]).bool()[:,None],*branch_states)
                errors["natural_branch_hidden"]=max(errors["natural_branch_hidden"],float((selected-h[:,t+1]).abs().max()))
                assert torch.equal(baseline,h[:,t])
                if t in (0,118):
                    for j in (2,1):
                        repeated=model.step(xs[j],baseline)[0]
                        assert torch.equal(repeated,branch_states[j-1])
                    future=_batch_inputs(rows.assign(outcome=1-rows.outcome),device=torch.device("cpu"),feedback_trials=120)
                    assert torch.equal(future,natural)
            if errors["natural_hidden"] != 0 or errors["natural_branch_hidden"] != 0:
                raise RuntimeError(f"strict natural replay failed {errors}")
            Lcf=model.actor(torch.from_numpy(hcf)).squeeze(-1).numpy()
        labels=history_labels(outcome,cue,true)
        payload={"hidden":hidden,"inputs":inputs,"actions":action,"outcomes":outcome,"rewards":reward,
                 "logits":logits.numpy(),"cf_hidden":hcf,"cf_inputs":cfinputs,"cf_logits":Lcf,
                 "delta_logits":Lcf-logits.numpy()[:,:119,None],"gates":gates,
                 "actor_weight":model.actor.weight.detach().numpy().reshape(-1),
                 "actor_bias":model.actor.bias.detach().numpy(),**labels}
        target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,**payload)
        audit={"version":VERSION,"seed":seed,"group":group,"passed":True,"states":24000,
               "transitions":23800,"source_hashes":hashes,"output_sha256":sha256(target),
               "errors":errors,"gates_axes":["episode","transition","natural/win/loss","r/z/n","unit"],
               "count_pre_trial21_variance":float(labels["opposite_count_pre"][:,20].var())}
        write_json(audit_path,audit)
        audits.append(audit)
        print(f"extract {seed} {group}: replay=0; gate={errors['gate_rebuild']:.2g}",flush=True)
    if sha256(cp)!=cp_hash:
        raise RuntimeError("checkpoint changed during extraction")
    return audits
