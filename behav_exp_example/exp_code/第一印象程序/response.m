function [haveres, totalScore] = response(window, Rect, prob, round,selectedName)
% 初始化总分
totalScore = 100;

% 初始化数据记录
haveres = zeros(round, 4); % 第一列记录选择，第二列记录反应时间，第三列记录对手的策略，第四列记录得分

% 生成对手的策略随机序列
opponentActions = generateOpponentActions(prob, round);

% 按钮文本/大小/位置
buttonWidth = 300;
buttonHeight = 150;
textSize = 65;
textColor = [0 0 0]; % 黑色
Screen('TextSize', window, textSize);

DrawFormattedText(window, double('接下来进行有反馈的回合'), 'center', Rect(4) * 0.4, textColor);
DrawFormattedText(window, double('按空格键开始'), 'center', Rect(4) * 0.5, textColor);
% 显示对手
DrawFormattedText(window,double('你的对手:'),  Rect(3) *0.1, Rect(4)*0.15, textColor);
DrawFormattedText(window, selectedName,  Rect(3)*0.1, Rect(4)*0.2, textColor);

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

% 进行round轮博弈
for i = 1:round

    ShowCursor('Arrow',window);
    % 显示总分
    DrawFormattedText(window, [double('总分：'), double(num2str(totalScore))], 2 * Rect(3) / 3, Rect(4)/5, textColor);
    % 显示对手
    DrawFormattedText(window,double('你的对手:'),  Rect(3) *0.1, Rect(4)*0.15, textColor);
    DrawFormattedText(window, selectedName,  Rect(3)*0.1, Rect(4)*0.2, textColor);

    % 显示选择提示
    DrawFormattedText(window, double('请选择是否合作:'), 'center', Rect(4) * 0.4, textColor);

    % 绘制合作和不合作按钮
    DrawButton(window, double('合作'), Rect(3) * 0.3, Rect(4) * 0.6, buttonWidth, buttonHeight, textSize, [255 255 255]);
    DrawButton(window, double('不合作'), Rect(3) * 0.7, Rect(4) * 0.6, buttonWidth, buttonHeight, textSize,  [255 255 255]);

    % 显示屏幕内容
    Screen('Flip', window);
    startTime = GetSecs;
    clicked = false;

    % 等待用户点击
    while ~clicked
        [x, y, buttons] = GetMouse;
        if any(buttons)
            if x >= Rect(3) * 0.3 - buttonWidth / 2 && x <= Rect(3) * 0.3 + buttonWidth / 2 && y >= Rect(4) * 0.6 - buttonHeight / 2 && y <= Rect(4) * 0.6 + buttonHeight / 2
                % 选择合作
                haveres(i, 1) = 1;
                haveres(i, 2) = GetSecs - startTime;
                clicked = true;
            elseif x >= Rect(3) * 0.7 - buttonWidth / 2 && x <= Rect(3) * 0.7 + buttonWidth / 2 && y >= Rect(4) * 0.6 - buttonHeight / 2 && y <= Rect(4) * 0.6 + buttonHeight / 2
                % 选择不合作
                haveres(i, 1) = 0;
                haveres(i, 2) = GetSecs - startTime;
                clicked = true;
            end
        end

        % 检查是否按下退出键
        [~, ~, keyCode] = KbCheck;
        if keyCode(KbName('ESCAPE'))
            sca;
            return;
        end
    end

    % 获取对手的策略
    opponentChoice = opponentActions(i);
    haveres(i, 3) = opponentChoice;

    % 计算得分并更新总分
    if (haveres(i, 1) == 1) && (opponentChoice == 1)
        % 双方合作
        score = 1;
    elseif (haveres(i, 1) == 1) && (opponentChoice == 0)
        % 我合作，对方不合作
        score = -1;
    elseif (haveres(i, 1) == 0) && (opponentChoice == 1)
        % 我不合作，对方合作
        score = 0;
    else
        % 双方不合作
        score = 0;
    end

    % 记录得分
    haveres(i, 4) = score;
    totalScore = totalScore + score;

    % 显示结果
    % 将动作编码转换为字符串
    myActionString = actionToString(haveres(i, 1));
    opponentActionString = actionToString(opponentChoice);

    % 根据得分确定文字描述
    if score >= 0
        scoreDescription = '获得';
    else
        scoreDescription = '失去';
    end

    % 显示结果
    % 构建每一行的字符串
    HideCursor;
    line1 = [double('你选择了'),double(myActionString)];
    line2 = [double('对方选择了'), double(opponentActionString)];
    line3 = [double('你'), double(scoreDescription), double(num2str(abs(score))), double('分')];

    % 分别显示每一行内容
    DrawFormattedText(window, line1, 'center', Rect(4) * 0.4, textColor);
    DrawFormattedText(window, line2, 'center', Rect(4) * 0.45, textColor);
    DrawFormattedText(window, line3, 'center', Rect(4) * 0.5, textColor);

    DrawFormattedText(window, [double('总分：'), double(num2str(totalScore))], 2 * Rect(3) / 3, Rect(4)/5, textColor);
    % 显示对手
    DrawFormattedText(window,double('你的对手:'),  Rect(3) *0.1, Rect(4)*0.15, textColor);
    DrawFormattedText(window, selectedName,  Rect(3)*0.1, Rect(4)*0.2, textColor);

    Screen('Flip', window);
    WaitSecs(2);
end

% 显示结束信息
DrawFormattedText(window, double('本次博弈结束'), 'center', Rect(4) * 0.4, textColor);
DrawFormattedText(window, double('按空格键进入下一步'), 'center', Rect(4) * 0.5, textColor);
% 显示对手
DrawFormattedText(window,double('你的对手:'),  Rect(3) *0.1, Rect(4)*0.15, textColor);
DrawFormattedText(window, selectedName,  Rect(3)*0.1, Rect(4)*0.2, textColor);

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
end

function DrawButton(window, text, centerX, centerY, width, height, textSize, textColor)
% 绘制按钮
Screen('TextSize', window, textSize);
Screen('FillRect', window, [0 0 0], [centerX - width / 2, centerY - height / 2, centerX + width / 2, centerY + height / 2]);
DrawButtonText(window, text, centerX - width / 2, centerY - height / 2, width, height, textSize, textColor);
end

function DrawButtonText(window, text, buttonX, buttonY, buttonWidth, buttonHeight, textSize, textColor)
% 设置文本大小
Screen('TextSize', window, textSize);
% 获取文本边界
textBounds = Screen('TextBounds', window, text);
textWidth = textBounds(3) - textBounds(1);
textHeight = textBounds(4) - textBounds(2);
% 计算文本位置，使其在按钮中央
textPosX = buttonX + (buttonWidth - textWidth) / 2;
textPosY = buttonY + (buttonHeight - textHeight) / 2 + 30;
% 绘制文本
DrawFormattedText(window, text, textPosX, textPosY, textColor);
end

function actionString = actionToString(action)
% 将动作编码转换为字符串
if action == 1
    actionString = '合作';
else
    actionString = '不合作';
end
end

function actions = generateOpponentActions(prob, round)
% 生成对手的策略随机序列
actions = zeros(1, round); % 预分配内存
numOnes = 0.2 * prob; % 每个块中1的数量
idx = 1; % 索引

for i = 1:(round / 20)
    % 生成当前块
    block = [ones(1, numOnes), zeros(1, 20 - numOnes)];
    % 随机打乱顺序
    block = block(randperm(20));
    % 将block复制到actions中
    actions(idx:idx + 19) = block;
    % 更新索引
    idx = idx + 20;
end
end

