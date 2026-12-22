function model = oCC_pack(model,mode)
%OCC_PACK Prepare an existing linear oCC/EoCC model for batched inference.
%   fast = oCC_pack(model); P = oCC_predict(fast,Xt);
%   Repack direct coefficients only. No training data or refit is needed.
%   The returned object is a prediction copy. Keep the original to inspect
%   individual weights. An enhanced model already has joint direct scores.
%   oCC_pack(model,'compact') also drops enhanced training diagnostics
%   and redundant non-kernel support lists. It preserves all coefficients,
%   input widths and any training rows needed for local corrections.
%   oCC_pack(model,'fast') requires an enhanced V8 or later model. It also
%   stores linear weights in label-by-column order for faster sparse
%   prediction. Kernel nodes keep the compact representation.
if nargin<2, mode='standard'; end
mode = validatestring(mode,{'standard','compact','fast'});
fast = strcmp(mode,'fast');
if fast && ~(isfield(model,'enhanced') && model.enhanced && ...
        isfield(model,'options') && isfield(model.options,'v8') && model.options.v8)
    error('oCC:Pack','Fast packing requires an enhanced V8 or later model.');
end
if isfield(model,'enhanced') && model.enhanced
    if fast && isfield(model,'calibration') && isfield(model.calibration,'force')
        model.calibration.force = full(model.calibration.force);
    end
    if fast || strcmp(mode,'compact')
        for i=1:numel(model.chains)
            q = model.chains{i};
            fields = {'info','prior','featureBudget','parentBudget','sampleCount', ...
                'maskMarginUsed','maskMarginIterations','maskMarginAttempted','ridgeRanking','screen'};
            if ~q.kernel, fields{end+1} = 'features'; end
            if fast && ~q.kernel && isfield(q,'W')
                q.linearT = q.W';
                fields{end+1} = 'W';
            end
            drop = intersect(fieldnames(q),fields);
            if ~isempty(drop), q = rmfield(q,drop); end
            model.chains{i} = q;
        end
    end
    return
end
for i=1:numel(model.chains)
    q = model.chains{i};
    if isfield(q,'direct'), continue; end
    L = numel(q.order);
    width = numel(q.columns);
    q.direct = zeros(width,L);
    for j=1:L
        if isempty(q.features{j}), continue; end
        q.direct(q.features{j},j) = q.weights{j};
    end
    if nnz(q.direct)<.15*numel(q.direct), q.direct = sparse(q.direct); end
    q = rmfield(q,'weights');
    model.chains{i} = q;
end
end
