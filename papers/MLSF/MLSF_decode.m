function P = MLSF_decode(R,forceOne,weight)
%MLSF_DECODE Optional set decision from calibrated marginal estimates.
%   [~,~,R] = MLSF_predict(model,X) requires fitted model.ranking.
%   P = MLSF_decode(R,model.nonempty) returns L-by-N binary predictions.
%   P = MLSF_decode(R,model) uses the V11 training-only decision rule.
%   A third scalar weight can also be specified with a logical forceOne.
%   Do not pass raw ridge scores. Each column is decoded independently.
%   For a prefix of length k, t is its total probability and b is the
%   total over all labels. Maximize a plug-in approximation to Example-F1
%   minus the weighted expected number of errors divided by max(b,1).
%   Dropping the k-independent expected positive count leaves the gain
%   below. Sorting is sufficient since the criterion increases with t.
if nargin<2, forceOne=false; end
if nargin<3, weight=.5; end
if isstruct(forceOne)
    if ~isfield(forceOne,'decision') || ~isfield(forceOne,'ranking')
        error('MLSF:Decoder','A fitted V11 calibration holdout is required.');
    end
    weight=forceOne.decision.weight;
    forceOne=forceOne.decision.force;
end
validateattributes(weight,{'numeric'},{'scalar','real','finite','nonnegative'});
validateattributes(forceOne,{'numeric','logical'},{'scalar','binary'});
validateattributes(R,{'double','single'},{'2d','real','finite','>=',0,'<=',1});
[L,n]=size(R);
if L==0, error('MLSF:RankScores','Expected at least one label.'); end
P=zeros(L,n);
for first=1:512:n
    cols=first:min(n,first+511);
    [s,order]=sort(full(double(R(:,cols))),1,'descend');
    t=cumsum(s,1);
    b=t(end,:);
    k=(1:L)';
    gain=2*t./(k+b)+weight*(2*t-k)./max(1,b);
    [value,count]=max(gain,[],1);
    if ~forceOne, count(value<=0)=0; end
    chosen=k<=count;
    block=zeros(size(s));
    id=order+L*(0:numel(cols)-1);
    block(id(chosen))=1;
    P(:,cols)=block;
end
end
