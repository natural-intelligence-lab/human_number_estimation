function res = NE_numberAxisOnset(firingRates, trialNum, w, decodingTime, varargin)
% NUMBERAXISONSET  Statistical onset of trajectory divergence along a dPCA axis.
%
%   Determines WHEN number-group trajectories start to separate along a fixed
%   population axis (e.g. dPCA "number component 1"), using:
%     (1) a cluster-based permutation test (Maris & Oostenveld 2007) for a
%         family-wise-error-corrected onset,
%     (2) a hierarchical bootstrap for confidence intervals on the trajectory
%         and on the onset time itself,
%     (3) a broken-stick (flat-then-linear) change-point fit as an independent,
%         threshold-free confirmation of the onset.
%
%   res = numberAxisOnset(firingRates, trialNum, w, decodingTime, ...)
%
% ---------------------------------------------------------------------------
% INPUTS
%   firingRates  : N x S x T x E array (neurons x conditions x time x trials),
%                  NaN-padded over the trial dimension. This is exactly your
%                  `firingRates` from NE_dPCA2.m.
%   trialNum     : N x S, valid trial count per (neuron, condition). Your
%                  `trialNum` (== lastValidIndices). Valid trials are 1:trialNum.
%   w            : N x 1 decoder for the axis of interest. See "GETTING w" below.
%   decodingTime : 1 x T (ms). Your `decodingTime` (time - 200).
%
% NAME-VALUE OPTIONS
%   'stages'       : struct array with fields .A, .B (vectors of condition
%                    indices into S) and .label. Default encodes the sequential
%                    binary split you see in the data:
%                       stage 1: {1}   vs {2,3,4}   (1-4 leaves first)
%                       stage 2: {2}   vs {3,4}     (5-7 vs {8-9,10-12})
%                       stage 3: {3}   vs {4}       (8-9 vs 10-12)
%                    (Here S=1..4 == number groups 1-4, 5-7, 8-9, 10-12.)
%   'nPerm'        : # label permutations for the cluster test   (default 1000)
%   'nBoot'        : # bootstrap resamples for onset CIs          (default 1000)
%   'kConsec'      : # consecutive supra-threshold bins required to declare a
%                    bootstrap/broken-stick onset                 (default 2)
%   'clusterAlpha' : cluster-forming per-bin threshold (two-sided) (default 0.05)
%   'clusterP'     : cluster-level significance                    (default 0.05)
%   'tMin'         : only search for onsets at decodingTime >= tMin (default 0)
%   'seed'         : RNG seed for reproducibility                  (default 1)
%   'doPlot'       : make per-stage figures                        (default true)
%
% OUTPUT  res(stage) with fields:
%   .label, .Dobs (1xT signed divergence), .thr (1xT cluster-forming threshold),
%   .clusters (struct: bins, mass, pval, sig), .onset (ms, cluster-based),
%   .onsetCI (2x1 bootstrap CI), .onsetDist (nBoot x1), .onsetFracDetected,
%   .knot (ms, broken-stick), .knotCI (2x1), .projA/.projB (1xT), .projCI ...
%
% ---------------------------------------------------------------------------
% GETTING w  (run once, in the workspace where you have W and whichMarg):
%   stimMarg = 1;                            % 'Stimulus' is marginalization 1
%   compIdx  = find(whichMarg == stimMarg);  % stimulus/number components, ordered
%   w        = W(:, compIdx(1));             % decoder for number component 1
%   % Sanity-check sign/scale against your plotted trajectory data1:
%   %   proj_f = arrayfun(@(f) w' * squeeze(nanmean(firingRates(:,f,:,:),4)), 1:4, 'uni',0);
%   %   corr(proj_1(:), squeeze(data1(1,1,:)))  % should be ~+/-1
%   % If the correlation is negative, flip: w = -w; (tests are two-sided, so
%   % sign only matters for interpreting the broken-stick direction.)
%
% ---------------------------------------------------------------------------
% CAVEATS (state these in the paper):
%   * FIXED AXIS. w is fit on the full (labelled) data, so there is residual
%     circularity in the AXIS (not in the statistic, which is linear/unbiased).
%     The permutation null re-uses the same fixed w, which is the standard
%     compromise. To remove axis circularity entirely, refit a number axis on
%     each train split / each permutation (expensive with full dPCA; a cheap
%     stand-in is regularized-LDA on condition means). Hook: see REFIT note.
%   * CAUSAL SMOOTHING. This function operates on whatever `firingRates` you
%     pass. Your upstream kernel (sigma=150 symmetric Gaussian) leaks post-onset
%     activity backward and will bias onsets EARLIER. Regenerate firingRates
%     with a causal half-Gaussian before trusting the numbers (snippet provided
%     separately).
% ---------------------------------------------------------------------------

% ----------------------------- parse options ------------------------------
p = inputParser;
defStages = struct( ...
    'A', {1, 2, 3}, ...
    'B', {[2 3 4], [3 4], 4}, ...
    'label', {'1-4 vs rest', '5-7 vs {8-9,10-12}', '8-9 vs 10-12'});
addParameter(p, 'stages', defStages);
addParameter(p, 'nPerm', 1000);
addParameter(p, 'nBoot', 1000);
addParameter(p, 'kConsec', 1);
addParameter(p, 'clusterAlpha', 0.05);
addParameter(p, 'clusterP', 0.05);
addParameter(p, 'tMin', 0);
addParameter(p, 'seed', 1);
addParameter(p, 'doPlot', true);
parse(p, varargin{:});
opt = p.Results;

rng(opt.seed);
[N, S, T, ~] = size(firingRates);
w = w(:);
assert(numel(w) == N, 'w must be N x 1.');
decodingTime = decodingTime(:).';
tMask = decodingTime >= opt.tMin;           % analysis window for onset search

res = struct([]);

% ============================ loop over stages ============================
for st = 1:numel(opt.stages)
    A = opt.stages(st).A;  B = opt.stages(st).B;

    % --- build per-neuron pooled trial matrices for sides A and B ---------
    % PA{n}, PB{n} are T x (#trials) for the pooled conditions on each side.
    % Neurons lacking trials on either side are dropped from this stage.
    PA = cell(N,1); PB = cell(N,1); keep = false(N,1);
    for n = 1:N
        PA{n} = gatherTrials(firingRates, trialNum, n, A);   % T x Ka
        PB{n} = gatherTrials(firingRates, trialNum, n, B);   % T x Kb
        keep(n) = size(PA{n},2) >= 1 && size(PB{n},2) >= 1;
    end
    PA = PA(keep); PB = PB(keep); wk = w(keep);
    Nk = numel(wk);

    % --- observed divergence D(t) = w' * (mean_A - mean_B) ----------------
    % (Difference cancels dPCA centering, so no re-centering is needed.)
    Dobs = computeD(PA, PB, wk);                              % 1 x T

    % --- permutation null: shuffle trial labels WITHIN each neuron --------
    Dperm = zeros(opt.nPerm, T);
    for pI = 1:opt.nPerm
        Dperm(pI,:) = computeDshuffled(PA, PB, wk);
    end

    % --- cluster-based permutation test -----------------------------------
    thr = quantile(abs(Dperm), 1 - opt.clusterAlpha, 1);     % per-bin threshold
    thr(~tMask) = Inf;                                        % no clusters pre-tMin
    permMax = zeros(opt.nPerm,1);
    for pI = 1:opt.nPerm
        permMax(pI) = maxClusterMass(abs(Dperm(pI,:)), thr);
    end
    obsClust = findClusters(abs(Dobs), thr);                  % struct array
    onset = NaN; sigMass = -Inf;
    for c = 1:numel(obsClust)
        pval = (1 + sum(permMax >= obsClust(c).mass)) / (opt.nPerm + 1);
        obsClust(c).pval = pval;
        obsClust(c).sig  = pval < opt.clusterP;
    end
    sigC = obsClust(arrayfun(@(x) x.sig, obsClust));
    if ~isempty(sigC)
        starts = arrayfun(@(x) x.bins(1), sigC);
        [~, ix] = min(starts);                               % earliest sig cluster
        onset = decodingTime(sigC(ix).bins(1));
    end

    % --- bootstrap CIs: trajectory ribbons + onset time -------------------
    idxT = find(tMask);
    projA_boot = zeros(opt.nBoot, T);
    projB_boot = zeros(opt.nBoot, T);
    onsetDist  = nan(opt.nBoot, 1);
    for bI = 1:opt.nBoot
        nb = randi(Nk, Nk, 1);                               % resample neurons
        PAb = cell(Nk,1); PBb = cell(Nk,1);
        for m = 1:Nk
            n = nb(m);
            PAb{m} = resampleCols(PA{n});                    % resample trials
            PBb{m} = resampleCols(PB{n});
        end
        wb = wk(nb);
        [Db, mA, mB] = computeD(PAb, PBb, wb);
        projA_boot(bI,:) = mA;  projB_boot(bI,:) = mB;
        onsetDist(bI) = firstOnset(abs(Db), thr, idxT, opt.kConsec, decodingTime);
    end
    onsetCI = prctile(onsetDist(~isnan(onsetDist)), [2.5 97.5]).';
    fracDet = mean(~isnan(onsetDist));

    % --- broken-stick (flat-then-linear) change-point on |Dobs| -----------
    [knot, knotCI] = brokenStick(abs(Dobs), decodingTime, tMask, ...
                                  PA, PB, wk, opt);

    % --- projections + ribbons for plotting -------------------------------
    [~, projA, projB] = computeD(PA, PB, wk);
    projA_CI = prctile(projA_boot, [2.5 97.5], 1);
    projB_CI = prctile(projB_boot, [2.5 97.5], 1);

    % --- pack -------------------------------------------------------------
    r.label     = opt.stages(st).label;
    r.Dobs      = Dobs;  r.thr = thr;  r.clusters = obsClust;
    r.onset     = onset;
    r.onsetCI   = onsetCI;   r.onsetDist = onsetDist;  r.onsetFracDetected = fracDet;
    r.knot      = knot;      r.knotCI = knotCI;
    r.projA     = projA;     r.projB = projB;
    r.projA_CI  = projA_CI;  r.projB_CI = projB_CI;
    r.decodingTime = decodingTime;
    r.Nneurons  = Nk;
    if isempty(res), res = r; else, res(st) = r; end %#ok<AGROW>

    fprintf(['[%s]  cluster onset = %s ms | boot 95%% CI [%s, %s] ' ...
             '(%.0f%% detected) | broken-stick knot = %s ms [%s, %s] | N=%d\n'], ...
        r.label, num2str(onset), num2str(round(onsetCI(1))), ...
        num2str(round(onsetCI(2))), 100*fracDet, num2str(round(knot)), ...
        num2str(round(knotCI(1))), num2str(round(knotCI(2))), Nk);
end

% ================================ plotting ================================
if opt.doPlot
    for st = 1:numel(res)
        r = res(st);
        figure('Color','w','Position',[100 100 640 420]);
        hold on
        fillCI(r.decodingTime, r.projA_CI, [0.80 0.20 0.20]);
        fillCI(r.decodingTime, r.projB_CI, [0.20 0.40 0.80]);
        plot(r.decodingTime, r.projA, '-', 'Color',[0.80 0.20 0.20], 'LineWidth',2);
        plot(r.decodingTime, r.projB, '-', 'Color',[0.20 0.40 0.80], 'LineWidth',2);
        % shade significant clusters
        yl = ylim;
        for c = 1:numel(r.clusters)
            if r.clusters(c).sig
                bb = r.clusters(c).bins;
                patch(r.decodingTime([bb(1) bb(end) bb(end) bb(1)]), ...
                      [yl(1) yl(1) yl(2) yl(2)], [0.5 0.5 0.5], ...
                      'FaceAlpha',0.12, 'EdgeColor','none');
            end
        end
        if ~isnan(r.onset)
            xline(r.onset, 'k-', 'LineWidth',1.5);
            plot(r.onsetCI, [yl(1) yl(1)]+0.02*range(yl), 'k-', 'LineWidth',3);
        end
        if ~isnan(r.knot), xline(r.knot, 'm--', 'LineWidth',1.2); end
        xline(0, 'k:'); ylim(yl);
        xlabel('Time (ms)'); ylabel('Projection on number axis 1');
        title(sprintf('%s   |   onset=%s ms  (knot=%s ms)', ...
              r.label, num2str(r.onset), num2str(round(r.knot))));
        set(gca,'FontSize',12,'LineWidth',1); box off
    end
end
end % ===================== end main function =============================


% ============================ local helpers ==============================
function M = gatherTrials(FR, trialNum, n, conds)
% Pool valid single-trial PSTHs across the given conditions -> T x Ktrials.
T = size(FR,3);  M = [];
for s = conds(:).'
    k = trialNum(n,s);
    if k >= 1
        M = [M, squeeze(FR(n, s, :, 1:k))]; %#ok<AGROW>  % T x k
    end
end
% guard against a single-trial squeeze collapsing to a row
if size(M,1) ~= T && numel(M) == T, M = M(:); end
end

function [D, mA, mB] = computeD(PA, PB, w)
% Signed divergence D(t) = w' * (mean_A - mean_B), plus the two projections.
T = size(PA{1},1);  aAcc = zeros(1,T);  bAcc = zeros(1,T);
for m = 1:numel(w)
    aAcc = aAcc + w(m) * mean(PA{m}, 2).';
    bAcc = bAcc + w(m) * mean(PB{m}, 2).';
end
mA = aAcc; mB = bAcc; D = mA - mB;
end

function D = computeDshuffled(PA, PB, w)
% Null: within each neuron, pool A+B trials and randomly re-split at the same
% sizes. Preserves each neuron's marginal firing; destroys A/B structure only.
T = size(PA{1},1);  acc = zeros(1,T);
for m = 1:numel(w)
    P = [PA{m}, PB{m}];  ka = size(PA{m},2);  K = size(P,2);
    perm = randperm(K);
    mA = mean(P(:, perm(1:ka)), 2).';
    mB = mean(P(:, perm(ka+1:end)), 2).';
    acc = acc + w(m) * (mA - mB);
end
D = acc;
end

function Pr = resampleCols(P)
% Bootstrap trials (columns) with replacement.
K = size(P,2);  Pr = P(:, randi(K, K, 1));
end

function C = findClusters(stat, thr)
% Contiguous runs where stat > thr; mass = sum(stat - thr) over the run.
above = stat > thr;
C = struct('bins',{},'mass',{},'pval',{},'sig',{});
d = diff([0 above 0]);
starts = find(d == 1);  stops = find(d == -1) - 1;
for i = 1:numel(starts)
    bins = starts(i):stops(i);
    C(i).bins = bins;
    C(i).mass = sum(stat(bins) - thr(bins));
    C(i).pval = NaN;  C(i).sig = false;
end
end

function mx = maxClusterMass(stat, thr)
C = findClusters(stat, thr);
if isempty(C), mx = 0; else, mx = max([C.mass]); end
end

function ons = firstOnset(stat, thr, idxT, k, decodingTime)
% First time (within idxT) with k consecutive supra-threshold bins.
ons = NaN;  above = stat > thr;
for i = idxT(1:end-k+1)
    if all(above(i:i+k-1))
        ons = decodingTime(i);  return
    end
end
end

function [knot, knotCI] = brokenStick(y, decodingTime, tMask, PA, PB, w, opt)
% Fit flat-baseline-then-linear model; knot = onset. Bootstrap neurons for CI.
idxT = find(tMask);
knot = fitKnot(y(idxT), decodingTime(idxT));
% bootstrap CI over neurons
Nk = numel(w);  kd = nan(opt.nBoot,1);
for bI = 1:opt.nBoot
    nb = randi(Nk, Nk, 1);
    PAb = PA(nb); PBb = PB(nb); wb = w(nb);
    Db = abs(computeD(PAb, PBb, wb));
    kd(bI) = fitKnot(Db(idxT), decodingTime(idxT));
end
knotCI = prctile(kd(~isnan(kd)), [2.5 97.5]).';
end

function knot = fitKnot(y, t)
% Grid-search the knot; for each candidate fit y = c (flat) then linear ramp,
% continuous at the knot: y_hat = c + slope*max(0, t - knot). LS over (c,slope).
y = y(:); t = t(:);  n = numel(t);
if n < 4, knot = NaN; return; end
cand = 2:(n-1);  sse = inf(size(cand));
for ii = 1:numel(cand)
    kx = cand(ii);
    x = max(0, t - t(kx));            % hinge basis
    Xd = [ones(n,1), x];
    beta = Xd \ y;
    sse(ii) = sum((y - Xd*beta).^2);
end
[~, best] = min(sse);
knot = t(cand(best));
end

function fillCI(x, ci, col)
x = x(:).';  lo = ci(1,:); hi = ci(2,:);
patch([x fliplr(x)], [lo fliplr(hi)], col, 'FaceAlpha',0.15, 'EdgeColor','none');
end

% ---------------------------------------------------------------------------
% REFIT note (removing axis circularity, optional upgrade):
%   Replace the fixed w with a per-resample axis. Cheap stand-in for full dPCA:
%   compute condition-mean matrix Mc (N x S) at a chosen window (or per-fold),
%   and take the top regularized-LDA / PCA direction that separates the number
%   groups on the TRAIN split, then project the TEST split. Loop that inside the
%   permutation/bootstrap. This propagates axis uncertainty into the onset CI.
% ---------------------------------------------------------------------------
