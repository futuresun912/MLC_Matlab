function [pred,scores,rankScores] = MLSF_predict(model,X,batchSize,outputFormat)
%MLSF_PREDICT Predict L-by-N decisions and pre-threshold scores.
%   MLSF_predict(model,X,512) processes at most 512 examples at a time.
%   MLSF_predict(model,X,512,'sparse') stores each decision block as
%   sparse double. The default is 'dense'. Scores stay dense if requested.
%   A zero-row X with D columns returns L-by-0 outputs.
%   Ridge scores are not probabilities. LIBSVM returns hard predictions.
%   The optional third output gives per-label logistic ranking scores
%   when fitted with rankCalibration=true. Otherwise it equals scores.
%   These estimates never affect the first two outputs.
compact = false;
if nargin>=4
    outputFormat = validatestring(outputFormat,{'dense','sparse'});
    compact = strcmp(outputFormat,'sparse');
end
validateattributes(X,{'numeric','logical'},{'2d','real','ncols',model.dimension});
if issparse(X)
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
if isfield(model,'options') && isfield(model.options,'textLinear') && ...
        model.options.textLinear && any(nonzeros(X)<0)
    error('MLSF:Text','Text weights must be nonnegative.');
end
if nargin<3 || isempty(batchSize), batchSize=512; end
validateattributes(batchSize,{'numeric'},{'scalar','real','integer','positive','finite'});
batchSize = double(batchSize);
n = size(X,1);
L = numel(model.prior);
if nargout>1, scores = zeros(L,n); end
if nargout>2, rankScores = zeros(L,n); end
if compact
    if n==0
        pred = sparse(L,0);
        return
    end
    blocks = cell(1,ceil(n/batchSize));
else
    pred = zeros(L,n);
end
cal = model.calibration;
baseOnly = cal.mix==0 && isfield(model,'options') && isfield(model.options,'v9') && model.options.v9;
for first=1:batchSize:n
    rows = first:min(n,first+batchSize-1);
    if baseOnly
        % A zero mixture never consumes ridge chain residuals.
        S = mlsf_scores(model,X(rows,:));
    else
        [a,b] = mlsf_scores(model,X(rows,:));
        S = a+cal.mix*(b-a);
    end
    if isfield(cal,'cubic') && cal.cubic
        S = mlsf_cubic_mix(model,X(rows,:),S);
    end
    if isfield(cal,'directV6') && cal.directV6
        S = mlsf_blend_v6(model,X(rows,:),S);
    end
    if isfield(cal,'evidenceWeight')
        h=mlsf_logit_v11(model,model.evidence,X(rows,:));
        w=cal.evidenceWeight;
        S=(1-w)*S+w./(1+exp(-h));
    end
    if compact
        blocks{1+(first-1)/batchSize} = double(sparse(mlsf_decide(model,S,cal)));
    else
        pred(:,rows) = mlsf_decide(model,S,cal);
    end
    if nargout>1, scores(:,rows) = S; end
    if nargout>2
        if isfield(model,'evidence') && isfield(model,'decision') && model.decision.mix>0
            if ~isfield(cal,'evidenceWeight')
                h=mlsf_logit_v11(model,model.evidence,X(rows,:));
            end
            rankScores(:,rows)=mlsf_rank_apply(model,S,h);
        else
            rankScores(:,rows)=mlsf_rank_apply(model,S);
        end
    end
end
if compact, pred = [blocks{:}]; end
end
