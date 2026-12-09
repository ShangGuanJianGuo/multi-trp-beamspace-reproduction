% IEEE Transactions Publication Figures for Cascade-Deep-pFedMoE (8x12, 96 windows)
% Uses pure MATLAB built-in colors: 'b', 'r', MATLAB default purple [0.4940 0.1840 0.5560]
% Solid bars with black borders (no hatch/dots), Chinese SimSun legends, Times New Roman axes.

clear; clc; close all;

outDir = 'C:\Users\ADMIN\Desktop\MoE+FL\rank_admission_covariance\beamspace_type2\network_scale\pre_wmmse_pfedmoe\figures';
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

purpleColor = [0.4940, 0.1840, 0.5560];
darkBlue = [0, 0, 0.80];
darkRed  = [0.75, 0, 0];

% =========================================================================
% FIGURE 1: Pure SE Improvement (%) over Dual-TRP RZF (Physical -> Old MoE -> New Cascade-Deep-pFedMoE)
% =========================================================================
xLabels1 = { ...
    'Fixed D\newline(Role-Aware)', ...
    'Old 6-Cand\newlinepFedMoE (6\times)', ...
    'Fixed E-full\newline(Interf., 1\times)', ...
    'Cascade-pFedMoE\newline(Early-Exit 1.85\times)', ...
    'Cascade-pFedMoE\newline(High-Gain 2.69\times)', ...
    'Deep-FedMoE\newline(Full Het-7)' ...
};

weakPct = [101.2, 119.9, 149.6, 160.1, 166.1, 173.8];
q25Pct  = [130.1, 146.3, 251.1, 318.2, 374.2, 424.2];
netPct  = [ 24.9,  24.7,  27.1,  25.0,  23.6,  22.4];

Y1 = [weakPct(:), q25Pct(:), netPct(:)];

fig1 = figure('Units', 'inches', 'Position', [1, 1, 7.35, 3.95], 'Color', 'w', 'Visible', 'off');
ax1 = axes(fig1, 'Position', [0.09, 0.22, 0.89, 0.73]);

b1 = bar(ax1, Y1, 'grouped', 'BarWidth', 0.82);
b1(1).FaceColor = 'b';
b1(2).FaceColor = 'r';
b1(3).FaceColor = purpleColor;
for k = 1:3
    b1(k).EdgeColor = 'k';
    b1(k).LineWidth = 0.8;
end

set(ax1, ...
    'FontName', 'Times New Roman', ...
    'FontSize', 8.8, ...
    'LineWidth', 0.85, ...
    'Box', 'on', ...
    'TickDir', 'in', ...
    'XLim', [0.45, 6.55], ...
    'YLim', [0, 480], ...
    'YTick', 0:50:450, ...
    'XTick', 1:6, ...
    'XTickLabel', xLabels1, ...
    'TickLabelInterpreter', 'tex', ...
    'YGrid', 'on', ...
    'XGrid', 'off', ...
    'GridLineStyle', '--', ...
    'GridColor', [0.5, 0.5, 0.5], ...
    'GridAlpha', 0.45);

ylabel(ax1, 'SE Improvement over Dual-TRP RZF (%)', 'FontName', 'Times New Roman', 'FontSize', 9.5);
xlabel(ax1, '8-TRP \times 12-UE (24 Streams, 96 Windows): Physical Baselines vs. Proposed Cascade-Deep-pFedMoE', ...
    'FontName', 'Times New Roman', 'FontSize', 8.8, 'FontAngle', 'italic');

lblCols = {darkBlue, darkRed, purpleColor};
for k = 1:3
    xPts = b1(k).XEndPoints;
    yPts = b1(k).YEndPoints;
    for i = 1:numel(xPts)
        dx = 0;
        if k == 1
            dx = -0.055;
        elseif k == 3
            dx = 0.055;
        end
        text(ax1, xPts(i) + dx, yPts(i) + 6.5, sprintf('+%.1f%%', yPts(i)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontName', 'Times New Roman', ...
            'FontSize', 6.4, ...
            'FontWeight', 'bold', ...
            'Color', lblCols{k});
    end
end

legend(ax1, ...
    {'弱用户平均 SE 提升 (%)', '最差 25% 弱用户 SE 提升 (%)', '全网平均 SE 提升 (%)'}, ...
    'Location', 'northwest', ...
    'FontName', 'SimSun', ...
    'FontSize', 8.6, ...
    'Box', 'on', ...
    'EdgeColor', 'k', ...
    'Color', 'w', ...
    'LineWidth', 0.75);

png1 = fullfile(outDir, 'fig_matlab_cascade_8x12_se_gain.png');
pdf1 = fullfile(outDir, 'fig_matlab_cascade_8x12_se_gain.pdf');
fig1Path = fullfile(outDir, 'fig_matlab_cascade_8x12_se_gain.fig');
exportgraphics(fig1, png1, 'Resolution', 600);
exportgraphics(fig1, pdf1, 'ContentType', 'vector');
savefig(fig1, fig1Path);

% =========================================================================
% FIGURE 2: 1x2 IEEE Double-Column (a) Compute-Performance Pareto  (b) Neural & FL Ablation
% =========================================================================
fig2 = figure('Units', 'inches', 'Position', [1, 1, 7.45, 3.55], 'Color', 'w', 'Visible', 'off');

% --- Panel (a): Average WMMSE Solves vs Protected Weak-UE Gain J ---
ax2a = axes(fig2, 'Position', [0.08, 0.19, 0.39, 0.72]);
hold(ax2a, 'on');

% Cascade-Deep-pFedMoE Early-Exit Pareto frontier
p_solves = [1.00, 1.74, 1.85, 2.19, 2.69, 7.00];
p_J      = [1.2795, 1.3049, 1.3247, 1.3197, 1.3415, 1.3600];
plot(ax2a, p_solves, p_J, '-o', 'Color', 'r', 'LineWidth', 1.7, 'MarkerFaceColor', 'r', ...
    'MarkerEdgeColor', 'k', 'MarkerSize', 6, 'DisplayName', '所提两级 Cascade-Deep-pFedMoE');

% Highlight operating points & key baselines
plot(ax2a, 1.00, 0.7707, 's', 'Color', 'k', 'MarkerFaceColor', [0.65 0.65 0.65], 'MarkerSize', 6.5, 'HandleVisibility', 'off');
text(ax2a, 1.18, 0.775, 'Fixed D (1\times)', 'FontName', 'Times New Roman', 'FontSize', 7.3);

plot(ax2a, 1.00, 0.9736, '^', 'Color', 'k', 'MarkerFaceColor', [0.45 0.45 0.45], 'MarkerSize', 6.5, 'HandleVisibility', 'off');
text(ax2a, 1.18, 0.975, 'Fixed A (1\times)', 'FontName', 'Times New Roman', 'FontSize', 7.3);

plot(ax2a, 1.00, 1.2795, 'p', 'Color', 'k', 'MarkerFaceColor', 'b', 'MarkerSize', 9, ...
    'DisplayName', '最强固定物理基线 Fixed E-full');
text(ax2a, 1.02, 1.195, 'Fixed E-full (74/96)', 'FontName', 'Times New Roman', 'FontSize', 7.0, 'Color', darkBlue);

plot(ax2a, 6.00, 0.9763, 'd', 'Color', 'k', 'MarkerFaceColor', purpleColor, 'MarkerSize', 7, ...
    'DisplayName', '旧 6 候选后置 pFedMoE (6\times)');
text(ax2a, 5.85, 0.915, 'Old 6-Cand MoE (6\times)', 'FontName', 'Times New Roman', 'FontSize', 7.0, ...
    'HorizontalAlignment', 'right', 'Color', purpleColor);

plot(ax2a, 1.81, 1.2462, 'v', 'Color', 'k', 'MarkerFaceColor', [0.2 0.7 0.2], 'MarkerSize', 6.5, ...
    'DisplayName', 'FedPer-ResMLP (2.2\times 参数)');

plot(ax2a, 7.00, 1.2481, 'x', 'Color', 'k', 'LineWidth', 1.4, 'MarkerSize', 7.5, 'HandleVisibility', 'off');
text(ax2a, 6.88, 1.205, 'Physics Direct (59/96)', 'FontName', 'Times New Roman', 'FontSize', 6.9, 'HorizontalAlignment', 'right');

% Clean zero-overlap annotations for Early-Exit sweet spots
text(ax2a, 0.78, 1.398, '1.85\times (76/96, -69% 算力)', 'FontName', 'SimSun', 'FontSize', 6.9, ...
    'FontWeight', 'bold', 'Color', darkRed);
plot(ax2a, [1.85, 1.85], [1.335, 1.380], ':', 'Color', darkRed, 'LineWidth', 0.9, 'HandleVisibility', 'off');
text(ax2a, 3.05, 1.285, '2.69\times (J=1.342)', 'FontName', 'Times New Roman', 'FontSize', 7.0, ...
    'FontWeight', 'bold', 'Color', darkRed);
plot(ax2a, [2.72, 3.00], [1.334, 1.295], ':', 'Color', darkRed, 'LineWidth', 0.9, 'HandleVisibility', 'off');

set(ax2a, 'FontName', 'Times New Roman', 'FontSize', 8.5, 'LineWidth', 0.85, 'Box', 'on', 'TickDir', 'in', ...
    'XLim', [0.6, 7.45], 'YLim', [0.70, 1.445], 'XTick', 1:7, 'YGrid', 'on', 'XGrid', 'on', ...
    'GridLineStyle', '--', 'GridAlpha', 0.4);
xlabel(ax2a, 'Average WMMSE Solves per Window (\times)', 'FontName', 'Times New Roman', 'FontSize', 8.8);
ylabel(ax2a, 'Protected Weak-UE Gain J (bit/s/Hz)', 'FontName', 'Times New Roman', 'FontSize', 8.8);
title(ax2a, '(a) Compute vs. Protected Gain J', 'FontName', 'Times New Roman', 'FontSize', 9.2, 'FontWeight', 'bold');
legend(ax2a, 'Location', 'southeast', 'FontName', 'SimSun', 'FontSize', 6.7, 'Box', 'on', 'EdgeColor', 'k');

% --- Panel (b): Neural Architecture & FL Ablation at ~1.85x Early-Exit (J comparison) ---
ax2b = axes(fig2, 'Position', [0.565, 0.21, 0.415, 0.70]);
hold(ax2b, 'on');

ablLabels = { ...
    'Old MoE\newline(6\times)', ...
    'FedPer-\newlineMLP', ...
    'Fixed\newlineE-full', ...
    'Global-\newlineMLP', ...
    'Uniform-\newlineMoE', ...
    'Global-\newlineFedMoE', ...
    'Cascade-\newlinepFedMoE' ...
};
ablJ = [0.9763, 1.2462, 1.2795, 1.2876, 1.3058, 1.3199, 1.3247];

b2 = bar(ax2b, 1:7, ablJ, 0.62, 'FaceColor', 'flat', 'EdgeColor', 'k', 'LineWidth', 0.8);
% Proper RGB triples for MATLAB CData!
b2.CData(1, :) = purpleColor;
b2.CData(2, :) = [0.30, 0.55, 0.90];
b2.CData(3, :) = [0.00, 0.00, 1.00];
b2.CData(4, :) = [0.30, 0.55, 0.90];
b2.CData(5, :) = [0.88, 0.45, 0.45];
b2.CData(6, :) = [0.92, 0.25, 0.25];
b2.CData(7, :) = [1.00, 0.00, 0.00];

yline(ax2b, 1.2795, '--b', 'LineWidth', 1.0);

for i = 1:7
    col = 'k';
    if i == 7, col = darkRed; end
    text(ax2b, i, ablJ(i) + 0.012, sprintf('%.3f', ablJ(i)), ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
        'FontName', 'Times New Roman', 'FontSize', 7.1, 'FontWeight', 'bold', 'Color', col);
end

text(ax2b, 4.0, 1.408, 'MoE 共享通信: 69 KB/轮 (-54% vs ResMLP 149 KB)', ...
    'HorizontalAlignment', 'center', 'FontName', 'SimSun', 'FontSize', 7.0, ...
    'BackgroundColor', 'w', 'EdgeColor', 'k', 'LineWidth', 0.6, 'Margin', 2);

set(ax2b, 'FontName', 'Times New Roman', 'FontSize', 7.3, 'LineWidth', 0.85, 'Box', 'on', 'TickDir', 'in', ...
    'XLim', [0.35, 7.65], 'YLim', [0.85, 1.45], 'XTick', 1:7, 'XTickLabel', ablLabels, ...
    'XTickLabelRotation', 0, 'TickLabelInterpreter', 'tex', 'YGrid', 'on', 'GridLineStyle', '--', 'GridAlpha', 0.4);
ylabel(ax2b, 'Protected Weak-UE Gain J (bit/s/Hz)', 'FontName', 'Times New Roman', 'FontSize', 8.8);
title(ax2b, '(b) Neural & FL Ablation (~1.85\times Early-Exit)', 'FontName', 'Times New Roman', 'FontSize', 9.2, 'FontWeight', 'bold');

png2 = fullfile(outDir, 'fig_matlab_cascade_8x12_pareto_ablation.png');
pdf2 = fullfile(outDir, 'fig_matlab_cascade_8x12_pareto_ablation.pdf');
fig2Path = fullfile(outDir, 'fig_matlab_cascade_8x12_pareto_ablation.fig');
exportgraphics(fig2, png2, 'Resolution', 600);
exportgraphics(fig2, pdf2, 'ContentType', 'vector');
savefig(fig2, fig2Path);

fprintf('MATLAB_CASCADE_FIGS_OK\n%s\n%s\n', png1, png2);
