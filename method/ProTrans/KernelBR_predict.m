function [H,S]=KernelBR_predict(model,T,batchSize)
%KERNELBR_PREDICT Apply a fitted KernelBR model to Nt-by-D query rows.
%   H=KernelBR_predict(model,T) returns L-by-Nt binary decisions. Request
%   [H,S] for the unbounded regression scores. batchSize optionally limits
%   query rows per block. The training map and threshold remain fixed.
%   See also KernelBR_fit.
validateattributes(T,{'numeric','logical'},{'real','2d','ncols',model.width});
if issparse(T)
    validateattributes(nonzeros(T),{'numeric','logical'},{'finite'});
else
    validateattributes(T,{'numeric','logical'},{'finite'});
end
step=model.step;
if nargin>=3
    validateattributes(batchSize,{'numeric'},{'real','finite','integer','positive','scalar'});
    step=min(step,double(batchSize));
end
n=size(T,1); L=size(model.weights,2);
H=zeros(L,n);
if nargout>1, S=zeros(L,n); end
if model.nonempty, labels=find(model.active); end
for first=1:step:n
    q=first:min(first+step-1,n);
    scores=model.weights'*kernelbr_block(model,double(T(q,:)));
    scores(~model.active,:)=0; scores(model.constantOne,:)=1;
    decisions=scores>=model.threshold;
    if model.nonempty
        empty=find(~any(decisions,1));
        if ~isempty(empty)
            % Never choose a label that was absent throughout training.
            [~,j]=max(scores(labels,empty),[],1);
            decisions(sub2ind(size(decisions),reshape(labels(j),1,[]),reshape(empty,1,[])))=true;
        end
    end
    H(:,q)=decisions;
    if nargout>1, S(:,q)=scores; end
end
end
