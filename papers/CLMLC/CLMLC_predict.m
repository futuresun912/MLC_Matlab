function [Yt,scores,route] = CLMLC_predict(model,Xt,batch,format)
%CLMLC_PREDICT Evaluate only the nearest local model for each test point.
%   [Yt,scores,route] = CLMLC_predict(model,Xt) returns L-by-Nt binary
%   decisions, decision scores (not probabilities), and Nt-by-1
%   cluster indices. Thresholding the scores at 0.5 yields Yt.
%   CLMLC_predict(model,Xt,batch) scores at most batch examples at a
%   time. With one output, only binary decisions persist across blocks.
%   Omit batch for the original, unblocked evaluation. An optional
%   fourth argument 'sparse' stores decisions as a sparse double
%   matrix. Scores and routes, if requested, retain their usual format.
if nargin<4
    compact = false;
else
    format = validatestring(format,{'dense','sparse'});
    compact = strcmp(format,'sparse');
end
width = size(model.projection,1);
if isfield(model,'shared'), width = model.map.width; end
validateattributes(Xt,{'numeric','logical'},{'2d','real','ncols',width});
nt = size(Xt,1);
if nargin>=3
    validateattributes(batch,{'numeric'},{'real','scalar','positive','integer','finite'});
    batch = double(batch);
    if batch<nt
        % Cache constants in this call only. Preserve the caller's model
        % and bound the extra transpose to 8 MiB for unpacked models.
        if isfield(model,'options') && isfield(model.options,'v12') && ...
                model.options.v12 && ~isfield(model,'packed') && ...
                (~model.map.binary || (issparse(Xt) && numel(model.shared)<=2^20))
            model = CLMLC_pack(model);
        end
        if compact
            parts = cell(1,ceil(nt/batch));
        else
            Yt = zeros(model.labels,nt);
        end
        if nargout>=2, scores = zeros(model.labels,nt); end
        if nargout>=3, route = zeros(nt,1); end
        for first=1:batch:nt
            ids = first:min(first+batch-1,nt);
            [values,whichCluster] = score_block(model,Xt(ids,:));
            if compact
                parts{1+(first-1)/batch} = double(sparse(values>=.5));
            else
                Yt(:,ids) = double(values>=.5);
            end
            if nargout>=2, scores(:,ids) = values; end
            if nargout>=3, route(ids) = whichCluster; end
            clear values
        end
        if compact, Yt = [parts{:}]; end
        return
    end
end
[scores,route] = score_block(model,Xt);
if compact
    Yt = double(sparse(scores>=.5));
else
    Yt = double(scores>=.5);
end
end

function [scores,route] = score_block(model,Xt)
cl_finite(Xt);
if isfield(model,'shared')
    [scores,route] = cl_fused_predict(model,double(Xt));
elseif isempty(model.calibration)
    [scores,route] = cl_channels(model,double(Xt),[1 0 0]);
else
    cal = model.calibration;
    [scores,route] = cl_channels(model,double(Xt),cal.weights);
    scores = scores+(0.5-cal.threshold);
    if model.nonempty
        empty = find(~any(scores>=0.5,1));
        if ~isempty(empty)
            top = cl_top(model,scores(:,empty),route(empty));
            scores(top+(empty-1)*model.labels) = 0.5;
        end
    end
end
end
