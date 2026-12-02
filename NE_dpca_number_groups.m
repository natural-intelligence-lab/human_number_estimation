%% dPCA on human single-unit data: number estimation task (dot condition)
%
% Pipeline
%   1. For each session, cut spike trains around dot onset and dot offset
%   2. Smooth with a Gaussian kernel and sum into 40 ms bins
%   3. Group trials into 4 number groups (dPCA stimulus conditions)
%   4. Keep neurons from the target regions
%   5. Run dPCA (stimulus vs. condition-independent)
%
% Requires MATLAB R2016b or later (local functions in scripts) and the
% dPCA toolbox (Kobak et al., 2016, eLife).

clear; clc;

%% ===== Settings =====
dataDir = '';  % folder containing the session folders
dpcaDir = '';  % dPCA toolbox: dPCA-master/matlab/
addpath(dpcaDir);

% Columns of photoBehavEvents
col.dotOn   = 2;
col.dotOff  = 3;
col.press1  = 4;
col.numStim = 12;

% Number groups used as dPCA stimulus conditions
numGroups = {1:4, 5:7, 8:9, 10:12};

% Analysis window (ms). Two segments are concatenated per trial:
%   segment 1: dot onset  - 200 to dot onset  + 1250
%   segment 2: dot offset - 500 to dot offset + 1399
win.preOn   = 200;
win.postOn  = 1250;
win.preOff  = 500;
win.postOff = 1400;
padMs = 100;            % extra ms on each side, removed after smoothing

% Smoothing and binning
sigma   = 150;          % Gaussian SD (ms)
halfWid = 100;          % kernel half width (ms)
binSize = 40;           % ms

x = -halfWid:halfWid;
kernel = exp(-x.^2 / (2*sigma^2)) / (sqrt(2*pi)*sigma);

segLen = (win.preOn + win.postOn + 1) + (win.preOff + win.postOff);
nBins  = floor(segLen / binSize);

% Brain regions
regionLabels  = {'hpc','ent','acc','ofc','thal','para-hpc','amy'};
targetRegions = {'ent','acc','ofc','para-hpc'};

% Rows of photoBehavEvents to drop in one session
% (session index follows the directory listing order)
excludeSession = 5;
excludeRows    = 120:160;

%% ===== Load and preprocess all sessions =====
listing  = dir(dataDir);
sessions = {listing(contains({listing.name}, 'YF')).name};

rates        = {};   % neuron x group cell, each cell is trials x bins
neuronRegion = [];   % region index per neuron (0 = not in regionLabels)
neuronID     = [];   % [session index, neuron index within session]

for s = 1:numel(sessions)
    [spikes, events, regions] = loadSession(fullfile(dataDir, sessions{s}, 'dot'));

    if s == excludeSession
        events(excludeRows, :) = [];
    end
    behavs = toNumeric(events);

    sessRates = extractRates(spikes, behavs, numGroups, col, win, padMs, ...
        kernel, binSize, nBins);

    nNeur = size(spikes, 1);
    [~, regionIdx] = ismember(renameRegions(regions), regionLabels);

    rates        = [rates; sessRates];                              %#ok<AGROW>
    neuronRegion = [neuronRegion; regionIdx];                       %#ok<AGROW>
    neuronID     = [neuronID; repmat(s, nNeur, 1), (1:nNeur)'];     %#ok<AGROW>
end

%% ===== (Optional) explained variance per region, bootstrapped =====
% o = struct('regions', [1 5 7], 'dispNames', {{'HPC','THAL','AMY'}}, ...
%            'nBoot', 1000, 'figDir', figDir);
% Rraw = NE_margVarBootstrap2(rates, neuronRegion, o);
% o.normalize = 'zscore';
% o.fileName  = 'Explained Variance per region zscored.pdf';
% Rz   = NE_margVarBootstrap2(rates, neuronRegion, o);   % every neuron weighted equally

%% ===== Keep neurons from target regions =====
[~, targetIdx] = ismember(targetRegions, regionLabels);
keep = [];
for r = targetIdx
    keep = [keep; find(neuronRegion == r)];                         %#ok<AGROW>
end
rates        = rates(keep, :);
neuronRegion = neuronRegion(keep);
neuronID     = neuronID(keep, :);

%% ===== Build dPCA input arrays =====
% firingRates        : N x S x T x E (padded with NaN)
% firingRatesAverage : N x S x T
% trialNum           : N x S
% N neurons, S number groups, T time bins, E max number of trials
[N, S]   = size(rates);
T        = nBins;
trialNum = cellfun(@(r) size(r, 1), rates);
E        = max(trialNum(:));

firingRates = nan(N, S, T, E);
for n = 1:N
    for c = 1:S
        k = trialNum(n, c);
        firingRates(n, c, :, 1:k) = reshape(rates{n, c}', [1 1 T k]);
    end
end
firingRatesAverage = mean(firingRates, 4, 'omitnan');

% Time axis: bin start relative to dot onset (ms).
% Note that the axis is continuous only up to win.postOn; after that it
% continues with the dot offset aligned segment.
time       = (0:T-1)' * binSize - win.preOn;
timeEvents = [0, win.postOn + win.preOff];   % dot onset, dot offset

%% ===== dPCA =====
% Parameters: 1 = stimulus (number group), 2 = time
combinedParams = {{1, [1 2]}, {2}};
margNames      = {'Stimulus', 'Condition-independent'};
margColours    = [23 100 171; 150 150 150] / 256;
isSimultaneous = false;

% Takes a few minutes. Afterwards you can reload with
%   load('tmp_optimalLambdas.mat', 'optimalLambda')
optimalLambda = dpca_optimizeLambda(firingRatesAverage, firingRates, trialNum, ...
    'combinedParams', combinedParams, ...
    'simultaneous',   isSimultaneous, ...
    'numRep',         2, ...              % use ~10 for final results
    'filename',       'tmp_optimalLambdas.mat');

Cnoise = dpca_getNoiseCovariance(firingRatesAverage, firingRates, trialNum, ...
    'simultaneous', isSimultaneous);

[W, V, whichMarg] = dpca(firingRatesAverage, 20, ...
    'combinedParams', combinedParams, ...
    'lambda',         optimalLambda, ...
    'Cnoise',         Cnoise);

explVar = dpca_explainedVariance(firingRatesAverage, W, V, ...
    'combinedParams', combinedParams);

[Xfull, Zfull, componentsToPlot] = dpca_plot(firingRatesAverage, W, V, @dpca_plot_default, ...
    'explainedVar',           explVar, ...
    'marginalizationNames',   margNames, ...
    'marginalizationColours', margColours, ...
    'whichMarg',              whichMarg, ...
    'time',                   time, ...
    'timeEvents',             timeEvents, ...
    'timeMarginalization',    2, ...      % index of 'Condition-independent'
    'legendSubplot',          16);


%% ===================== Local functions =====================

function [spikes, events, regions] = loadSession(sessDir)
% Load every .mat file in a session folder and return the needed variables.
files = dir(fullfile(sessDir, '*.mat'));
d = struct();
for k = 1:numel(files)
    tmp = load(fullfile(sessDir, files(k).name));
    fn  = fieldnames(tmp);
    for f = 1:numel(fn)
        d.(fn{f}) = tmp.(fn{f});
    end
end

if isfield(d, 'spikesDot')
    spikes = d.spikesDot;
else
    spikes = d.spikes;
end
events  = d.photoBehavEvents;
regions = d.regionsVect(:);
end


function behavs = toNumeric(events)
% Convert the behavioral event table to a numeric matrix ('true'/'false' to 1/0).
behavs = table2array(events);
if ~isnumeric(behavs)
    behavs = string(behavs);
    behavs(behavs == "true")  = "1";
    behavs(behavs == "false") = "0";
    behavs = str2double(behavs);
end
end


function regions = renameRegions(regions)
% Harmonize region names with regionLabels.
regions(strcmp(regions, 'OFC/vmPFC')) = {'ofc'};
regions(strcmp(regions, 'thalamus'))  = {'thal'};
end


function sessRates = extractRates(spikes, behavs, numGroups, col, win, padMs, kernel, binSize, nBins)
% Smoothed and binned spike counts for each neuron and number group.
% Output: nNeuron x nGroup cell, each cell is trials (sorted by RT) x bins.
nNeur     = size(spikes, 1);
nGroup    = numel(numGroups);
sessRates = cell(nNeur, nGroup);

for g = 1:nGroup
    trials = behavs(ismember(behavs(:, col.numStim), numGroups{g}), :);

    rt = trials(:, col.press1) - trials(:, col.dotOff);
    [~, order] = sort(rt);
    trials = trials(order, :);

    nTr = size(trials, 1);
    X   = nan(nTr, nBins, nNeur);
    for tr = 1:nTr
        tOn  = round(trials(tr, col.dotOn));
        tOff = round(trials(tr, col.dotOff));

        seg = [spikes(:, tOn  - win.preOn - padMs : tOn  + win.postOn), ...
               spikes(:, tOff - win.preOff        : tOff + win.postOff - 1 + padMs)];

        sm = conv2(double(full(seg)), kernel, 'same');
        sm = sm(:, padMs+1 : end-padMs);

        X(tr, :, :) = permute(binSum(sm, binSize, nBins), [3 2 1]);
    end

    for n = 1:nNeur
        sessRates{n, g} = X(:, :, n);
    end
end
end


function binned = binSum(x, binSize, nBins)
% Sum over non-overlapping bins. Leftover samples at the end are dropped.
x      = x(:, 1:nBins*binSize);
binned = reshape(sum(reshape(x, size(x, 1), binSize, nBins), 2), size(x, 1), nBins);
end
