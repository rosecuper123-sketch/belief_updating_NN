clear;
clc;
sca;

% 初始化Psychtoolbox
Screen('Preference', 'SkipSyncTests', 0);
Screen('Preference', 'TextEncodingLocale', 'UTF-8');

% 从 Excel 文件中读取名字列表
data = readtable('names.xlsx', 'VariableNamingRule', 'preserve');
names = data{:, 1}; % 假设名字在第一列

% 设置初始参数
textColor = [0 0 0];%黑色
textSize= 65;
prob1 = 70 ; %对手1的合作概率
prob2 = 30 ; %对手2的名义合作概率
prob3 = 50 ; %对手2的实际合作概率

round1 = 20 ;%正式实验中60次：对手1的有反馈轮次，测试时一定要 20 的倍数
round2 = 20 ;%正式实验中100次：


% 获取被试信息
prompt = {'Subject Number','Gender[1 = m, 2 = f]','Age','Handeness[1 = left, 2 = right]'};
title = 'Exp infor'; % The title of the dialog box
definput = {'','','',''}; % Default input value(s)
%Using inputdlg() to obtain information and save it to cell array
data = inputdlg(prompt,title,[1, 50],definput)';

% 创建PTB窗口
[window, Rect] = PsychImaging('OpenWindow', 0, [255 255 255]); % 白色背景
KbName('UnifyKeyNames'); % 使键盘名称统一跨不同操作系统
Screen('TextFont', window, 'Simsun');


%实验开始指导语
Screen('TextSize', window, textSize);
DrawFormattedText(window, double('欢迎参加本次实验！') , 'center', Rect(4) * 0.35, textColor);
DrawFormattedText(window, double('在本次实验中你将与真人参加两次双人博弈'), 'center', Rect(4) * 0.4, textColor);
DrawFormattedText(window, double('你需要选取你的博弈对象，并根据指导完成博弈'), 'center', Rect(4) * 0.45, textColor);
DrawFormattedText(window, double('按任意键进入实验'), 'center', Rect(4) * 0.6, textColor);
Screen('Flip', window);
while true
    % 等待按键输入
    [keyIsDown, ~, keyCode] = KbCheck;
    if keyIsDown
        if keyCode(KbName('Space'))
            break;
        end
    end
end

% 选人
[selectedName, namesleft] = choosename(window, Rect, names, textSize, textColor, prob1);

% 前测
[estimation.point1, estimation.range1] = estimation(window, Rect);

DrawFormattedText(window, double('博弈规则：') , 'center', Rect(4) * 0.35, textColor);
DrawFormattedText(window, double('双方都合作，你获得1分'), 'center', Rect(4) * 0.4, textColor);
DrawFormattedText(window, double('你选择合作而对方不合作，你失去1分'), 'center', Rect(4) * 0.45, textColor);
DrawFormattedText(window, double('你选择不合作，获得0分'), 'center', Rect(4) * 0.5, textColor);
DrawFormattedText(window, double('原始分数为100分'), 'center', Rect(4) * 0.55, textColor);
DrawFormattedText(window, double('按空格键进入下一步'), 'center', Rect(4) * 0.5, textColor);
Screen('Flip', window);
while true
    % 等待按键输入
    [keyIsDown, ~, keyCode] = KbCheck;
    if keyIsDown
        if keyCode(KbName('Space'))
            break;
        end
    end
end

%20次无反馈
[nores1] = noresponse(window, Rect);

%60次有反馈
[haveres1, totalScore1] = response(window, Rect, prob1, round1);

% 后测
[estimation.point2, estimation.range2] = estimation(window, Rect);

%实验中过渡指导语
Screen('TextSize', window, textSize);
DrawFormattedText(window, double('你已经完成一组实验！') , 'center', Rect(4) * 0.35, textColor);
DrawFormattedText(window, double('接下来将更换对手再次博弈'), 'center', Rect(4) * 0.4, textColor);
DrawFormattedText(window, double('你需要选取你的博弈对象，并根据指导完成博弈'), 'center', Rect(4) * 0.45, textColor);
DrawFormattedText(window, double('按空格键进入实验'), 'center', Rect(4) * 0.6, textColor);
Screen('Flip', window);
while true
    % 等待按键输入
    [keyIsDown, ~, keyCode] = KbCheck;
    if keyIsDown
        if keyCode(KbName('Space'))
            break;
        end
    end
end

% 调用 choosename 函数
choosename(window, Rect, namesleft, textSize, textColor,prob2);

% 前测
[estimation.point3, estimation.range3] = estimation(window, Rect);

%20次无反馈
[nores2] = noresponse(window, Rect);

%100次有反馈
[haveres2, totalScore2] = response(window, Rect, prob3, round2);

% 后测
[estimation.point4, estimation.range4] = estimation(window, Rect);



%WaitSecs(ISI);
DrawFormattedText(window, double('实验结束'), 'center', Rect(4) * 0.4, [255,255,255]);
DrawFormattedText(window, double('感谢参与！'), 'center', Rect(4) * 0.5, [255,255,255]);
Screen('Flip', window);
WaitSecs(2);

% 关闭窗口
sca;
Priority(0); % 恢复正常优先级
subjectNumber=data{1};
gender=data{2};
age=data{3};
handedness=data{4};
datafile=['EXp_sub' subjectNumber '_' gender '_' age '_' handedness];
path=pwd;
save([path '/data/' datafile '.mat' ],"estimation","nores1","haveres1","totalScore1","nores2","haveres2","totalScore2");




