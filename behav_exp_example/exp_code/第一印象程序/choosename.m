function [selectedName, namesleft] = choosename(window, Rect, names, textSize, textColor, probability)
% 初始化
isRunning = true;
isSelecting = true;
currentName = '';
nameIndex = 1;
namesleft = names; % 初始化剩余名字名单

% 按钮参数
buttonWidth = 300;
buttonHeight = 150;
% 选择按钮位置
selectButtonX = 2 * Rect(3) / 3;
selectButtonY = (Rect(4) - buttonHeight) / 2;
% 确认和取消按钮位置
confirmButtonX = 2 * Rect(3) / 3;
confirmButtonY = Rect(4) / 3;
cancelButtonX = 2 * Rect(3) / 3;
cancelButtonY = 2 * Rect(4) / 3;

ShowCursor('Arrow',window);

while isRunning
    % 绘制顶部文本
    Screen('TextSize', window, textSize);
    DrawFormattedText(window, double('请选择你的对手:'), 'center', Rect(4) * 0.3, textColor); % 注意注意注意！！这里因为是中文所以必须要用double转换。。。

    if isSelecting
        % 滚动播放名字
        currentName = names{nameIndex};
        nameIndex = randperm(length(names)) ;
        WaitSecs(0.04); % 控制滚动速度

        % 绘制名字
        DrawFormattedText(window, currentName, 'center', 'center', textColor);

        % 绘制选择按钮
        Screen('FillRect', window, [0 0 0], [selectButtonX selectButtonY selectButtonX + buttonWidth selectButtonY + buttonHeight]);
        DrawButtonText(window, double('选择'), selectButtonX, selectButtonY + 40, buttonWidth, buttonHeight, textSize, [255 255 255]);

        % 检查鼠标点击
        [x, y, buttons] = GetMouse;
        if buttons(1) && x >= selectButtonX && x <= selectButtonX + buttonWidth && y >= selectButtonY && y <= selectButtonY + buttonHeight
            isSelecting = false;
            WaitSecs(0.2); % 添加一个短暂的等待时间来防止多次点击
        end
    else
        % 绘制名字
        DrawFormattedText(window, currentName, 'center', 'center', textColor);

        % 绘制确认按钮
        Screen('FillRect', window, [0 0 0], [confirmButtonX confirmButtonY confirmButtonX + buttonWidth confirmButtonY + buttonHeight]);
        DrawButtonText(window, double('确认'), confirmButtonX, confirmButtonY + 40, buttonWidth, buttonHeight, textSize, [255 255 255]);

        % 绘制取消按钮
        Screen('FillRect', window, [0 0 0], [cancelButtonX cancelButtonY cancelButtonX + buttonWidth cancelButtonY + buttonHeight]);
        DrawButtonText(window, double('返回'), cancelButtonX, cancelButtonY + 40, buttonWidth, buttonHeight, textSize, [255 255 255]);

        % 检查鼠标点击
        [x, y, buttons] = GetMouse;
        if buttons(1)
            if x >= confirmButtonX && x <= confirmButtonX + buttonWidth && y >= confirmButtonY && y <= confirmButtonY + buttonHeight
                % 确认按钮点击
                isRunning = false; 
                HideCursor;
            elseif x >= cancelButtonX && x <= cancelButtonX + buttonWidth && y >= cancelButtonY && y <= cancelButtonY + buttonHeight
                % 取消按钮点击
                isSelecting = true;
                WaitSecs(0.2); % 添加一个短暂的等待时间来防止多次点击
            end
        end
    end

    % 显示屏幕内容
    Screen('Flip', window);
end

% 剔除选中的名字
namesleft(strcmp(namesleft, currentName)) = [];


% 构建要显示的完整字符串
prob = sprintf('%d%%', probability);
DrawFormattedText(window, double('你选择了:'), 'center', Rect(4) * 0.3, textColor);
DrawFormattedText(window, currentName, 'center', Rect(4) * 0.35, textColor);
% 显示历史合作概率为，并设置字体较大
DrawFormattedText(window, double('历史合作概率为'), 'center', Rect(4) * 0.45, textColor);
Screen('TextSize', window, 70);  % 调整字体大小
redColor = [255 0 0];  % 红色
DrawFormattedText(window, double(prob), 'center', Rect(4) * 0.5, redColor);
Screen('TextSize', window, textSize);  % 恢复字体大小
DrawFormattedText(window, double('按空格键进入下一步'), 'center', Rect(4) * 0.6, textColor);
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

% 返回选中的名字
selectedName = currentName;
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
textPosY = buttonY + (buttonHeight - textHeight) / 2;
% 绘制文本
DrawFormattedText(window, text, textPosX, textPosY, textColor);
end
