function G = NE_familyFitK(RDMS, subjIdx, winCenters, opts)
% NE_familyFitK  Fit the two-system number-line family to the group RDM over
%                time and trace the individuated range k*(t) (Fig. 3F).
%
% FAMILY
%   The model with boundary k places the numerosities at positions f_k(n)
%   and predicts the dissimilarity d_k(i,j) = |f_k(i) - f_k(j)|.
%     n <= k   f = n                        individuated numbers, unit spacing
%     n >  k   f = (k+1) + c*log(n/(k+1))   second system follows Weber's law
%                                           (opts.tail = 'weber', c = opts.tailScale)
%              f = k+1                      one shared position (opts.tail = 'flat')
%   k = maxN is the linear number line. k = maxN-1 predicts the same
%   distances and is dropped, as is any other duplicate member.
%
% PIPELINE
%   1. Each participant's RDM is z-scored in each time bin over the pairs
%      among the numerosities shared by all participants, and the RDMs are
%      averaged across participants. Pairs of larger numerosities come from
%      the participants who viewed them.
%   2. The group RDM is averaged in time windows (opts.binWin, opts.binStep).
%      No window straddles opts.seamMs.
%   3. In each window every k is fitted to all pairs of numerosities. The
%      fit is the squared Pearson correlation between dissimilarities and
%      model distances, with negative correlations set to zero.
%   4. k*(t) is the k with the highest fit. Significance of the family fit
%      uses a numerosity-label permutation of the group RDM in which the
%      null statistic is the best fit over k, with cluster correction across
%      time. k* is interpreted only within significant clusters.
%   5. A bootstrap over participants (resample, pool again, fit again) gives
%      the percentile interval of k*(t) and of the Spearman correlation
%      between k* and time.
%
% INPUTS
%   RDMS         {nSubj x 1} cell of [n x n x W0] RDM stacks, where n is the
%                largest numerosity of that participant
%   subjIdx      indices of the participants to include
%   winCenters   [1 x W0] bin centers of the RDM stacks (ms)
%   opts         struct with optional fields (default in brackets)
%     kList            boundaries to fit                             [1:maxN]
%     tail             'weber' or 'flat'                             ['weber']
%     tailScale        c of the Weber tail, required for 'weber'
%     binWin, binStep  width and step of the time windows (ms)       [400, 50]
%     seamMs           time-axis value where the second epoch starts []
%     nPerm            label permutations                            [2000]
%     formingP         cluster-forming threshold                     [0.05]
%     clusterAlpha     cluster-level alpha                           [0.05]
%     nBoot            bootstrap resamples                           [1000]
%     ciPct            percentiles of the bootstrap interval         [2.5 97.5]
%     plotFrom         first time shown in the figure (ms)           [0]
%     figDir           folder for the figure, '' to skip saving      ['']
%     doPlot           draw the figure                               [true]
%     rngSeed          random seed                                   [7]
%
% OUTPUT G
%   tOut, kList      window centers (ms) and fitted boundaries
%   R2               fit [Wt x nK]
%   kStar, maxR2     best k and its fit in each window
%   sig, p, clusters cluster-corrected significance of the family fit
%   kCI, kBoot       bootstrap interval and samples of k*(t)
%   rho, rhoCI, rhoP Spearman correlation between k* and time over the
%                    significant windows, its bootstrap interval and P value
%   tail, tailC, nPairs, N, opts
%
% USAGE
%   opts = struct('seamMs', 1300, 'kList', 1:16, 'tail', 'weber', 'tailScale', c);
%   G = NE_familyFitK(RDMS, subjIdx, tvec, opts);

def = struct('kList', [], 'tail', 'weber', 'tailScale', [], ...
    'binWin', 400, 'binStep', 50, 'seamMs', [], ...
    'nPerm', 2000, 'formingP', 0.05, 'clusterAlpha', 0.05, ...
    'nBoot', 1000, 'ciPct', [2.5 97.5], ...
    'plotFrom', 0, 'figDir', '', 'doPlot', true, 'rngSeed', 7);
if nargin < 4 || isempty(opts), opts = struct(); end
fn = fieldnames(def);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = def.(fn{i}); end
end
rng(opts.rngSeed);

tailC = opts.tailScale;
if strcmpi(opts.tail, 'weber')
    assert(~isempty(tailC), 'opts.tailScale is required for tail = ''weber''.');
elseif isempty(tailC)
    tailC = 0;
end

W0  = numel(winCenters);
use = subjIdx(:).';
use = use(~cellfun(@isempty, RDMS(use)));
S   = numel(use);
assert(S >= 3, 'Need at least 3 participants.');
sizes = cellfun(@(R) size(R, 1), RDMS(use));
maxN  = max(sizes);            % largest numerosity of any participant
nCom  = min(sizes);            % numerosities shared by all participants
if isempty(opts.kList), kL = 1:maxN; else, kL = opts.kList(:).'; end

% ---------- normalize each participant and pool ----------
Rsub  = cell(1, S);            % kept for the bootstrap
accum = zeros(maxN, maxN, W0); cnt = zeros(maxN, maxN, W0);
for k = 1:S
    Rsub{k} = normalizeRDM(RDMS{use(k)}, nCom, maxN, W0);
    add = isfinite(Rsub{k}); Rz = Rsub{k}; Rz(~add) = 0;
    accum = accum + Rz; cnt = cnt + add;
end
comb = symFill(accum ./ cnt);

% ---------- time windows ----------
[tOut, T] = rebinMatrix(winCenters, opts);
Wt   = numel(tOut);
tcol = tOut(:);

% ---------- pairs and family distances ----------
[I, J]  = find(triu(true(maxN), 1));
covered = all(cnt > 0, 3);
keepP   = covered(sub2ind([maxN maxN], I, J));
ri = I(keepP); ci = J(keepP); nP = numel(ri);
linP0 = sub2ind([maxN maxN], ri, ci);

Dk = zeros(nP, numel(kL));
for q = 1:numel(kL)
    f = famPos(maxN, kL(q), opts.tail, tailC);
    Dk(:, q) = abs(f(ci) - f(ri));
end
keepK = std(Dk, 0, 1) > eps;                 % drop members with constant distances
kL = kL(keepK); Dk = Dk(:, keepK);
dup = false(1, size(Dk, 2));                 % drop members identical to a larger k
for q = 1:size(Dk, 2) - 1
    if any(max(abs(Dk(:, q+1:end) - Dk(:, q)), [], 1) < 1e-12), dup(q) = true; end
end
kL = kL(~dup); Dk = Dk(:, ~dup);

% ---------- observed fit and k*(t) ----------
combV = reshape(comb, maxN*maxN, W0);
Y     = rebinNan(combV(linP0, :), T);                  % [nP x Wt]
R2    = posR2(corr(Y, Dk, 'rows', 'complete'));        % [Wt x nK]
[maxR2, ki] = max(R2, [], 2);
kStar = reshape(kL(ki), [], 1);
kStar(all(isnan(R2), 2)) = NaN;

% ---------- permutation null: shuffle numerosity labels, best fit over k ----------
nullMax = nan(opts.nPerm, Wt);
for p = 1:opts.nPerm
    pp  = randperm(maxN);
    lin = sub2ind([maxN maxN], reshape(pp(ri), [], 1), reshape(pp(ci), [], 1));
    Yp  = rebinNan(combV(lin, :), T);
    r2p = posR2(corr(Yp, Dk, 'rows', 'complete'));
    nullMax(p, :) = max(r2p, [], 2).';
end
[sig, cl, pw] = clusterPerm(maxR2.', nullMax, opts.formingP, opts.clusterAlpha);
sig = sig(:);

% ---------- bootstrap over participants ----------
Ys = cell(1, S);
for k = 1:S
    V = reshape(Rsub{k}, maxN*maxN, W0);
    Ys{k} = rebinNan(V(linP0, :), T);                  % [nP x Wt], NaN where not covered
end
kBoot = nan(opts.nBoot, Wt);
rhoB  = nan(opts.nBoot, 1);
for b = 1:opts.nBoot
    pick = randi(S, 1, S);
    Sm = zeros(nP, Wt); Cn = zeros(nP, Wt);
    for s = pick
        V = Ys{s}; g = isfinite(V); Vz = V; Vz(~g) = 0;
        Sm = Sm + Vz; Cn = Cn + g;
    end
    Yb  = Sm ./ Cn;                                    % NaN rows if no covering participant was drawn
    r2b = posR2(corr(Yb, Dk, 'rows', 'complete'));
    [~, kib] = max(r2b, [], 2);
    kb = reshape(kL(kib), [], 1);
    kb(all(isnan(r2b), 2)) = NaN;
    kBoot(b, :) = kb.';
    ok = isfinite(kb) & sig;
    if nnz(ok) >= 5, rhoB(b) = corr(tcol(ok), kb(ok), 'type', 'Spearman'); end
end

% ---------- pack, print, plot ----------
G = struct();
G.tOut = tOut; G.kList = kL;
G.R2 = R2; G.maxR2 = maxR2; G.kStar = kStar;
G.kCI = prctile(kBoot, opts.ciPct, 1); G.kBoot = kBoot;
G.sig = sig; G.clusters = cl; G.p = pw(:);
G.rho   = corrSafe(tcol(sig), kStar(sig));
G.rhoB  = rhoB;
G.rhoCI = prctile(rhoB, opts.ciPct);
G.rhoP  = (1 + sum(rhoB <= 0)) / (sum(isfinite(rhoB)) + 1);
G.nPairs = nP; G.N = S; G.tail = opts.tail; G.tailC = tailC; G.opts = opts;

printFamily(G, opts);
if opts.doPlot, plotFamily(G, opts); end
end


% =========================================================================
function f = famPos(maxN, k, tail, c)
% Positions of the numerosities on the line for boundary k.
n = (1:maxN).'; f = n; beyond = n > k;
switch lower(tail)
    case 'weber', f(beyond) = (k+1) + c*log(n(beyond)/(k+1));
    case 'flat',  f(beyond) = k+1;
    otherwise, error('tail must be ''weber'' or ''flat''.');
end
end


function R2 = posR2(r)
% Squared correlation with negative correlations set to zero.
r(~isfinite(r)) = NaN; r(r < 0) = 0;
R2 = r.^2;
end


function r = corrSafe(x, y)
ok = isfinite(x) & isfinite(y);
if nnz(ok) >= 5, r = corr(x(ok), y(ok), 'type', 'Spearman'); else, r = NaN; end
end


function Rf = normalizeRDM(R, nCom, maxN, W0)
% Z-score one participant's RDM stack in each time bin with the mean and SD
% over the pairs among numerosities 1 to nCom (shared by all participants),
% and pad the stack to maxN x maxN with NaN.
n = size(R, 1);
[Ic, Jc] = find(triu(true(nCom), 1));
linC = sub2ind([n n], Ic, Jc);
Rn = nan(size(R));
for w = 1:W0
    Dw = R(:, :, w);
    v  = Dw(linC); v = v(isfinite(v));
    if numel(v) < 3, continue; end
    mu = mean(v); sd = std(v);
    if ~isfinite(sd) || sd < eps, sd = 1; end
    Rn(:, :, w) = (Dw - mu) / sd;
end
Rn = symFill(Rn);
Rf = nan(maxN, maxN, W0);
Rf(1:n, 1:n, :) = Rn;
end


function A = symFill(A)
% Make each matrix of the stack symmetric, filling NaN from the transpose.
At = permute(A, [2 1 3]);
m  = isnan(A) & ~isnan(At);
A(m) = At(m);
A = (A + permute(A, [2 1 3])) / 2;
end


function [tOut, T] = rebinMatrix(winCenters, opts)
% Averaging matrix T [W0 x Wt] for time windows of width opts.binWin stepped
% by opts.binStep. No window mixes bins from the two sides of opts.seamMs.
W0   = numel(winCenters);
tOut = winCenters(1):opts.binStep:winCenters(end);
if isempty(opts.seamMs)
    side0 = ones(1, W0); sideT = ones(size(tOut));
else
    side0 = double(winCenters >= opts.seamMs); sideT = double(tOut >= opts.seamMs);
end
half  = opts.binWin / 2;
T     = zeros(W0, numel(tOut));
keepT = false(size(tOut));
for j = 1:numel(tOut)
    sel = abs(winCenters - tOut(j)) <= half & side0 == sideT(j);
    if any(sel), T(sel, j) = 1 / nnz(sel); keepT(j) = true; end
end
tOut = tOut(keepT); T = T(:, keepT);
end


function out = rebinNan(V, T)
% Time rebinning that averages the finite entries only, per row.
Gm = isfinite(V); Vz = V; Vz(~Gm) = 0;
Wn = double(Gm) * T;
out = (Vz * T) ./ Wn;
out(Wn == 0) = NaN;
end


function [sig, cl, pw] = clusterPerm(obs, nulls, formingP, clusterAlpha)
% Cluster-based permutation test across time (Maris and Oostenveld, 2007).
% Windows above the (1 - formingP) quantile of the null form clusters. The
% mass of each cluster (summed excess above threshold) is compared with the
% largest cluster mass of every permutation.
nPm = size(nulls, 1);
thr = quantile(nulls, 1 - formingP, 1);
[om, oi] = clusMass(obs - thr, obs > thr);
nmax = zeros(nPm, 1);
for p = 1:nPm
    m = clusMass(nulls(p, :) - thr, nulls(p, :) > thr);
    if ~isempty(m), nmax(p) = max(m); end
end
sig = false(1, numel(obs)); pw = ones(1, numel(obs));
cl  = struct('mass', {}, 'p', {}, 'range', {});
for c = 1:numel(om)
    pc = (1 + sum(nmax >= om(c))) / (nPm + 1);
    pw(oi{c}) = pc;
    if pc < clusterAlpha, sig(oi{c}) = true; end
    cl(end+1) = struct('mass', om(c), 'p', pc, 'range', [oi{c}(1) oi{c}(end)]); %#ok<AGROW>
end
end


function [mass, idx] = clusMass(x, sup)
% Mass and indices of each run of consecutive true values in sup.
mass = []; idx = {};
d  = diff([0 sup 0]);
s0 = find(d == 1); e0 = find(d == -1) - 1;
for i = 1:numel(s0)
    seg = s0(i):e0(i);
    mass(end+1) = sum(x(seg)); idx{end+1} = seg; %#ok<AGROW>
end
end


function printFamily(G, opts)
t = G.tOut;
fprintf('\n===== Family fit k*(t) (group RDM; %d participants; %d pairs) =====\n', G.N, G.nPairs);
if strcmpi(G.tail, 'weber')
    fprintf('  second system: Weber tail, c = %.3f\n', G.tailC);
else
    fprintf('  second system: flat tail (all numbers beyond k at one position)\n');
end
fprintf('  windows %d ms, step %d ms; k = %d..%d (%d members); %d permutations; %d bootstraps\n', ...
    opts.binWin, opts.binStep, G.kList(1), G.kList(end), numel(G.kList), opts.nPerm, opts.nBoot);
sc = G.clusters(arrayfun(@(c) c.p < opts.clusterAlpha, G.clusters));
if isempty(sc)
    fprintf('  family fit: no significant cluster\n');
else
    fprintf('  family fit significant: ');
    for c = 1:numel(sc)
        r = sc(c).range;
        fprintf('%d-%d ms (p = %.4f) ', round(t(r(1))), round(t(r(2))), sc(c).p);
    end
    fprintf('\n');
end
w1 = find(G.sig, 1); w2 = find(G.sig, 1, 'last');
if ~isempty(w1)
    fprintf('  first significant window: %d ms, k* = %d (bootstrap CI %.0f-%.0f)\n', ...
        round(t(w1)), G.kStar(w1), G.kCI(1, w1), G.kCI(2, w1));
    fprintf('  last significant window:  %d ms, k* = %d (bootstrap CI %.0f-%.0f)\n', ...
        round(t(w2)), G.kStar(w2), G.kCI(1, w2), G.kCI(2, w2));
end
fprintf('  increase over time: Spearman rho(k*, t) = %.2f, bootstrap CI [%.2f %.2f], p = %.4f\n', ...
    G.rho, G.rhoCI(1), G.rhoCI(2), G.rhoP);
fprintf('======================================================================\n');
end


function plotFamily(G, opts)
% Fig. 3F. Fit as a function of k and time. Black line, k*(t). Dashed lines,
% bootstrap interval. Both are drawn only where the family fit is significant.
t = G.tOut; kL = G.kList; seam = opts.seamMs;
f = figure('Color', 'w', 'Position', [257 332 923 535]);
tiledlayout(1, 20, 'TileSpacing', 'compact');
keep = t >= opts.plotFrom;
if isempty(seam)
    tiles = {keep}; offs = 0; starts = 1; spans = 20; labs = {'Time (ms)'};
else
    tiles = {keep & t < seam, keep & t >= seam}; offs = [0 seam]; starts = [1 10]; spans = [9 11];
    labs  = {'Time from dot on (ms)', 'Time from delay on (ms)'};
end
cmax = max(G.R2(:), [], 'omitnan');
if ~isfinite(cmax) || cmax <= 0, cmax = 1; end

% The k grid is not evenly spaced (k = maxN-1 is dropped), so the heatmap
% has one row per fitted k and k* is mapped onto those rows.
nK   = numel(kL);
kpos = @(v) interp1(kL, 1:nK, v);
tk   = ismember(kL, [1 4 8 12 16]);
if ~any(tk), tk = true(size(kL)); end

ks = G.kStar;       ks(~G.sig) = NaN;
c1 = G.kCI(1, :).'; c1(~G.sig) = NaN;
c2 = G.kCI(2, :).'; c2(~G.sig) = NaN;
for ii = 1:numel(tiles)
    sel = tiles{ii};
    if ~any(sel), continue; end
    ax = nexttile(starts(ii), [1 spans(ii)]); hold(ax, 'on');
    tt = t(sel) - offs(ii);
    imagesc(ax, tt, 1:nK, G.R2(sel, :).'); axis(ax, 'xy');
    clim(ax, [0 cmax]);
    plot(ax, tt, kpos(ks(sel)), 'k-',  'LineWidth', 2.4);
    plot(ax, tt, kpos(c1(sel)), 'k--', 'LineWidth', 1);
    plot(ax, tt, kpos(c2(sel)), 'k--', 'LineWidth', 1);
    sm = G.sig(sel).'; d = diff([0 sm 0]); s0 = find(d == 1); e0 = find(d == -1) - 1;
    for i = 1:numel(s0)
        plot(ax, [tt(s0(i)) tt(e0(i))], [0.45 0.45], 'w-', 'LineWidth', 6);   % significant windows
    end
    ylim(ax, [0.2 nK+0.5]); xlim(ax, [tt(1) tt(end)]);
    yticks(ax, find(tk)); yticklabels(ax, string(kL(tk)));
    xlabel(ax, labs{ii});
    if ii == 1, ylabel(ax, 'Individuated range k'); else, yticks(ax, []); end
    set(ax, 'FontSize', 20, 'Box', 'off', 'Layer', 'top');
    if ii == numel(tiles)
        cb = colorbar(ax); cb.Label.String = 'Model fit R^2'; cb.Label.FontSize = 20;
    end
end

if ~isempty(opts.figDir)
    if ~exist(opts.figDir, 'dir'), mkdir(opts.figDir); end
    exportgraphics(f, fullfile(opts.figDir, 'NE_familyFitK.eps'), 'ContentType', 'vector', 'BackgroundColor', 'none');
end
end
