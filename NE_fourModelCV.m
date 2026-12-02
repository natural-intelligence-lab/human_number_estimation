function G = NE_fourModelCV(splitFcn, subjIdx, winCenters, opts)
% NE_fourModelCV  Cross-validated comparison of four number-line models (Fig. 3D).
%
% MODELS
%   Each model places the numerosities at positions on a line and predicts
%   the dissimilarity of two numerosities as the distance between their
%   positions.
%     1L   one-system, linear spacing    d(i,j) = |i - j|
%     1W   one-system, Weber spacing     d(i,j) = |log i - log j|
%     2S   two-system, static boundary   family member k, one k for the whole trial
%     2D   two-system, dynamic boundary  family member k, one k per time window
%   Two-system family, positions f_k(n)
%     n <= k   f = n                        individuated numbers, unit spacing
%     n >  k   f = (k+1) + c*log(n/(k+1))   second system follows Weber's law
%                                           (opts.tail = 'weber', c = opts.tailScale)
%              f = k+1                      one shared position (opts.tail = 'flat')
%   1L is the family member k = maxN and 2S is 2D with a constant k. The
%   models are nested, so they are compared out of sample.
%
% CROSS-VALIDATION
%   For repetition r and fold f, splitFcn returns per-participant RDMs built
%   from disjoint sets of trials (training and test). Each set is z-scored
%   per participant and time bin over the pairs among the numerosities
%   shared by all participants, averaged across participants, and averaged
%   in time windows.
%     training RDM   k of 2S    = k with the highest mean fit within opts.fixWin
%                    k(t) of 2D = k with the highest fit in each window
%     test RDM       Pearson correlation between model distances and
%                    dissimilarities for all four models, parameters frozen
%   The fit of a model is one number. The signed correlation is averaged
%   over the windows in opts.sumWin and over folds and repetitions, then
%   negative values are set to zero and the result is squared.
%   Chance level comes from permuting the numerosity labels, with the same
%   permutation applied to the training and test RDMs (opts.nPerm).
%
% INPUTS
%   splitFcn     function handle, [RDMS_tr, RDMS_te] = splitFcn(r, f). Each
%                output is a {nSubj x 1} cell of [n x n x W0] RDM stacks,
%                where n is the largest numerosity of that participant.
%   subjIdx      indices of the participants to include
%   winCenters   [1 x W0] bin centers of the RDM stacks (ms)
%   opts         struct with optional fields (default in brackets)
%     nRep, nFold      repetitions and folds                         [1, 3]
%     kList            boundaries of the two-system family           [1:maxN]
%     tail             'weber' or 'flat'                             ['weber']
%     tailScale        c of the Weber tail, required for 'weber'
%     binWin, binStep  width and step of the time windows (ms)       [400, 50]
%     seamMs           time-axis value where the second epoch starts.
%                      No window straddles it.                       []
%     fixWin           windows used to choose k of 2S (ms)           [300 Inf]
%     sumWin           windows averaged into the fit (ms)            [0 Inf]
%     nPerm            label permutations                            [200]
%     figDir           folder for the figure, '' to skip saving      ['']
%     doPlot           draw the figure                               [true]
%     rngSeed          random seed                                   [7]
%
% OUTPUT G
%   st           summary per model [1L 1W 2S 2D]
%     .R2            cross-validated fit
%     .rep           fit within each repetition [nRep x 4]
%     .lo, .hi       2.5th and 97.5th percentile across repetitions
%     .chance95, .p  permutation chance level and P value
%     .diffMean, .diffLo, .diffHi, .diffFrac
%                    differences 2D - 2S, 2D - 1L, 2D - 1W across repetitions
%                    and the fraction of repetitions in which 2D fits better
%   kFix         k of 2S in each split [nRep*nFold x 1]
%   kDyn         k(t) of 2D in each split [nRep*nFold x Wt]
%   rTeSplit     signed test correlation [nRep*nFold x Wt x 4]
%   tOut, kList, fixSel, sumSel, tail, tailC, opts
%
% USAGE
%   opts = struct('nRep', 20, 'nFold', 3, 'seamMs', 1300, 'tail', 'weber', 'tailScale', c);
%   G = NE_fourModelCV(@(r, f) makeSplitRDMs(r, f), subjIdx, tvec, opts);

def = struct('nRep', 1, 'nFold', 3, 'kList', [], 'tail', 'weber', 'tailScale', [], ...
    'binWin', 400, 'binStep', 50, 'seamMs', [], 'fixWin', [300 Inf], 'sumWin', [0 Inf], ...
    'nPerm', 200, 'figDir', '', 'doPlot', true, 'rngSeed', 7);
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

nRep = opts.nRep; nFold = opts.nFold; nRF = nRep * nFold;
W0   = numel(winCenters);

% ---------- first split: participants, number ranges, time windows ----------
[Rtr, Rte] = splitFcn(1, 1);
use = subjIdx(:).';
use = use(~cellfun(@isempty, Rtr(use)));
S   = numel(use);
assert(S >= 3, 'Need at least 3 participants.');
sizes = cellfun(@(R) size(R, 1), Rtr(use));
maxN  = max(sizes);            % largest numerosity of any participant
nCom  = min(sizes);            % numerosities shared by all participants
if isempty(opts.kList), kL = 1:maxN; else, kL = opts.kList(:).'; end

[tOut, T] = rebinMatrix(winCenters, opts);
Wt     = numel(tOut);
fixSel = tOut >= opts.fixWin(1) & tOut <= opts.fixWin(2);
sumSel = tOut >= opts.sumWin(1) & tOut <= opts.sumWin(2);
assert(any(fixSel), 'fixWin selects no windows.');
assert(any(sumSel), 'sumWin selects no windows.');

% ---------- pool across participants and rebin every split ----------
Ctr  = cell(nRF, 1);           % group training RDMs [maxN^2 x Wt]
Cte  = cell(nRF, 1);           % group test RDMs
covM = true(maxN);             % pairs covered in every split
q = 0;
for r = 1:nRep
    for f = 1:nFold
        q = q + 1;
        if q > 1, [Rtr, Rte] = splitFcn(r, f); end
        [combTr, cntTr] = poolRDMs(Rtr, use, maxN, nCom, W0);
        [combTe, cntTe] = poolRDMs(Rte, use, maxN, nCom, W0);
        Ctr{q} = rebinNan(reshape(combTr, maxN*maxN, W0), T);
        Cte{q} = rebinNan(reshape(combTe, maxN*maxN, W0), T);
        covM   = covM & any(cntTr > 0, 3) & any(cntTe > 0, 3);
    end
end

% ---------- pairs and model distances ----------
[I, J] = find(triu(true(maxN), 1));
keepP  = covM(sub2ind([maxN maxN], I, J));
ri = I(keepP); ci = J(keepP); nP = numel(ri);
lin0 = sub2ind([maxN maxN], ri, ci);

nums = (1:maxN).';
d1L  = abs(nums(ci) - nums(ri));
d1W  = abs(log(nums(ci)) - log(nums(ri)));
Dk   = zeros(nP, numel(kL));
for k = 1:numel(kL)
    f = famPos(maxN, kL(k), opts.tail, tailC);
    Dk(:, k) = abs(f(ci) - f(ri));
end
keepK = std(Dk, 0, 1) > eps;                 % drop members with constant distances
kL = kL(keepK); Dk = Dk(:, keepK);
dup = false(1, size(Dk, 2));                 % drop members identical to a larger k
for k = 1:size(Dk, 2) - 1
    if any(max(abs(Dk(:, k+1:end) - Dk(:, k)), [], 1) < 1e-12), dup(k) = true; end
end
kL = kL(~dup); Dk = Dk(:, ~dup);

% ---------- train on the training RDM, score on the test RDM ----------
models   = {'1L one-system linear', '1W one-system Weber', '2S two-system static', '2D two-system dynamic'};
rTeSplit = nan(nRF, Wt, 4);
kDyn     = nan(nRF, Wt);
kFix     = nan(nRF, 1);
for q = 1:nRF
    [rt, kd, kf] = evalSplit(Ctr{q}(lin0, :), Cte{q}(lin0, :), d1L, d1W, Dk, kL, fixSel);
    rTeSplit(q, :, :) = reshape(rt, [1 Wt 4]);
    kDyn(q, :) = kd.';
    kFix(q)    = kf;
end

% ---------- chance level: same label permutation on training and test ----------
nullST = nan(opts.nPerm, 4);
for p = 1:opts.nPerm
    pp   = randperm(maxN);
    linP = sub2ind([maxN maxN], reshape(pp(ri), [], 1), reshape(pp(ci), [], 1));
    accR = zeros(Wt, 4); cntR = zeros(Wt, 4);
    for q = 1:nRF
        rt = evalSplit(Ctr{q}(linP, :), Cte{q}(linP, :), d1L, d1W, Dk, kL, fixSel);
        gr = isfinite(rt); rt(~gr) = 0;
        accR = accR + rt; cntR = cntR + gr;
    end
    rbar = accR ./ max(cntR, 1);
    nullST(p, :) = max(mean(rbar(sumSel, :), 1, 'omitnan'), 0).^2;
end

% ---------- one cross-validated fit per model ----------
% The signed correlation is averaged over windows and splits first, then
% rectified and squared, exactly as for the permutation null.
repOf = reshape(repmat(1:nRep, nFold, 1), [], 1);                        % repetition of each split
stR   = reshape(mean(rTeSplit(:, sumSel, :), 2, 'omitnan'), [nRF 4]);    % per split, mean r over windows
stRep = nan(nRep, 4);
for r = 1:nRep
    stRep(r, :) = max(mean(stR(repOf == r, :), 1, 'omitnan'), 0).^2;
end

pairs = [4 3; 4 1; 4 2];
st = struct();
st.window   = [tOut(find(sumSel, 1)) tOut(find(sumSel, 1, 'last'))];
st.R2       = max(mean(stR, 1, 'omitnan'), 0).^2;
st.lo       = prctile(stRep, 2.5, 1);
st.hi       = prctile(stRep, 97.5, 1);
st.rep      = stRep;
st.split    = max(stR, 0).^2;
st.null     = nullST;
st.chance95 = prctile(nullST, 95, 1);
st.p        = (1 + sum(nullST >= st.R2, 1)) / (opts.nPerm + 1);
st.diffName = {'2D - 2S', '2D - 1L', '2D - 1W'};
st.diffMean = nan(1, 3); st.diffLo = nan(1, 3); st.diffHi = nan(1, 3); st.diffFrac = nan(1, 3);
for d = 1:3
    dv = stRep(:, pairs(d, 1)) - stRep(:, pairs(d, 2));
    st.diffMean(d) = mean(dv, 'omitnan');
    st.diffLo(d)   = prctile(dv, 2.5);
    st.diffHi(d)   = prctile(dv, 97.5);
    st.diffFrac(d) = mean(dv > 0);
end

% ---------- pack, print, plot ----------
G = struct();
G.tOut = tOut; G.models = models; G.kList = kL;
G.nRep = nRep; G.nFold = nFold; G.N = S; G.nPairs = nP;
G.tail = opts.tail; G.tailC = tailC;
G.kDyn = kDyn; G.kFix = kFix;
G.fixSel = fixSel(:); G.sumSel = sumSel(:);
G.st = st; G.rTeSplit = rTeSplit; G.opts = opts;

printCV(G, opts);
if opts.doPlot
    try
        plotST(G, opts);
    catch me
        warning('NE_fourModelCV:plot', 'Plotting failed (%s). Results are returned in G regardless.', me.message);
    end
end
end


% =========================================================================
function [rTe, kDyn, kFix] = evalSplit(Ytr, Yte, d1L, d1W, Dk, kL, fixSel)
% Choose k of 2S and k(t) of 2D on the training RDM, then return the signed
% test correlation of the four models [Wt x 4].
R2tr = fitCols(Ytr, Dk);                                   % [Wt x nK]
[~, ki] = max(R2tr, [], 2);
kDyn = reshape(kL(ki), [], 1);
kDyn(all(isnan(R2tr), 2)) = NaN;
[~, kf] = max(mean(R2tr(fixSel, :), 1, 'omitnan'));
kFix = kL(kf);

[~, rte] = fitCols(Yte, [d1L d1W Dk]);                     % [Wt x (2 + nK)]
Wt  = size(Yte, 2);
rTe = nan(Wt, 4);
rTe(:, 1) = rte(:, 1);
rTe(:, 2) = rte(:, 2);
rTe(:, 3) = rte(:, 2 + kf);
for w = 1:Wt
    if isfinite(kDyn(w)), rTe(w, 4) = rte(w, 2 + ki(w)); end
end
end


function [R2, r] = fitCols(Y, D)
% Pearson correlation of each column of Y with each column of D over the
% finite rows. r is signed. R2 is r squared with negative r set to zero.
Wt = size(Y, 2);
R2 = nan(Wt, size(D, 2)); r = nan(Wt, size(D, 2));
for w = 1:Wt
    y = Y(:, w); ok = isfinite(y);
    if nnz(ok) < 5, continue; end
    rr = corr(y(ok), D(ok, :));
    rr(~isfinite(rr)) = NaN;
    r(w, :) = rr;
    rp = rr; rp(rp < 0) = 0;
    R2(w, :) = rp.^2;
end
end


function f = famPos(maxN, k, tail, c)
% Positions of the numerosities on the line for boundary k.
n = (1:maxN).'; f = n; beyond = n > k;
switch lower(tail)
    case 'weber', f(beyond) = (k+1) + c*log(n(beyond)/(k+1));
    case 'flat',  f(beyond) = k+1;
    otherwise, error('tail must be ''weber'' or ''flat''.');
end
end


function [comb, cnt] = poolRDMs(RDMS, use, maxN, nCom, W0)
% Group RDM: normalize each participant, then average over the participants
% that have each pair. cnt is the number of participants per pair and bin.
accum = zeros(maxN, maxN, W0); cnt = zeros(maxN, maxN, W0);
for k = 1:numel(use)
    Rf  = normalizeRDM(RDMS{use(k)}, nCom, maxN, W0);
    add = isfinite(Rf); Rf(~add) = 0;
    accum = accum + Rf; cnt = cnt + add;
end
comb = symFill(accum ./ cnt);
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


function printCV(G, opts)
st = G.st; t = G.tOut; fs = G.fixSel;
fprintf('\n===== Four-model cross-validation (%d reps x %d folds; %d participants; %d pairs) =====\n', ...
    G.nRep, G.nFold, G.N, G.nPairs);
fprintf('  windows %d ms, step %d ms; %d label permutations\n', opts.binWin, opts.binStep, opts.nPerm);
if strcmpi(G.tail, 'weber')
    fprintf('  second system: Weber tail, c = %.3f\n', G.tailC);
else
    fprintf('  second system: flat tail (all numbers beyond k at one position)\n');
end
fprintf('  2S fixed k (chosen over %d-%d ms): median %g, IQR [%g %g]\n', ...
    round(t(find(fs, 1))), round(t(find(fs, 1, 'last'))), ...
    median(G.kFix, 'omitnan'), prctile(G.kFix, 25), prctile(G.kFix, 75));
fprintf('  fit over %d-%d ms\n', round(st.window(1)), round(st.window(2)));
for m = 1:4
    fprintf('  %-26s R2 = %.3f (2.5-97.5%% across reps %.3f-%.3f), chance95 = %.3f, p = %.4f\n', ...
        G.models{m}, st.R2(m), st.lo(m), st.hi(m), st.chance95(m), st.p(m));
end
for d = 1:3
    fprintf('  %s: %+.3f, across reps [%+.3f %+.3f], 2D better in %.0f%% of reps\n', ...
        st.diffName{d}, st.diffMean(d), st.diffLo(d), st.diffHi(d), 100*st.diffFrac(d));
end
fprintf('=========================================================================================\n');
end


function plotST(G, opts)
% Fig. 3D. Violin and dots, fit within each repetition. Thick line, the fit
% over all repetitions (G.st.R2).
st    = G.st;
col   = [0.45 0.45 0.45; 0.39 0.58 0.93; 0.90 0.60 0.20; 0.80 0.20 0.20];
short = {'1L', '1W', '2S', '2D'};
hw    = 0.36;                                   % half width of a violin
f  = figure('Color', 'w', 'Position', [300 273 741 597]);
ax = axes(f); hold(ax, 'on');
for m = 1:4
    v = st.rep(:, m); v = v(isfinite(v));
    if numel(v) >= 3
        pad = max(0.35*std(v), 1e-4);
        [dens, xi] = ksdensity(v, 'Support', [min(v)-pad max(v)+pad], 'BoundaryCorrection', 'reflection');
        dens = dens / max(dens) * hw;
        patch(ax, [m-dens fliplr(m+dens)], [xi fliplr(xi)], col(m, :), 'FaceAlpha', 0.35, ...
            'EdgeColor', col(m, :), 'LineWidth', 1.2);
    end
    plot(ax, [m-0.6*hw m+0.6*hw], [st.R2(m) st.R2(m)], 'Color', 0.75*col(m, :), 'LineWidth', 3);
    jit = m + 0.45*hw*(rand(numel(v), 1) - 0.5);
    scatter(ax, jit, v, 16, [.15 .15 .15], 'filled', 'MarkerFaceAlpha', 0.5);
end
xlim(ax, [0.4 4.6]);
xticks(ax, 1:4); xticklabels(ax, short);
ylabel(ax, 'Cross-validated fit R^2');
set(ax, 'FontSize', 20, 'Box', 'off', 'TickDir', 'out');

if isempty(opts.figDir), return; end
try
    if ~exist(opts.figDir, 'dir'), mkdir(opts.figDir); end
    exportgraphics(f, fullfile(opts.figDir, 'NE_fourModelCV_summary.pdf'), 'ContentType', 'vector', 'BackgroundColor', 'none');
catch me
    warning('NE_fourModelCV:export', 'Could not export the figure (%s). Figure left open.', me.message);
end
end
