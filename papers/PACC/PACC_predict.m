function [Y,logJoint,marginals,diagnostics]=PACC_predict(model,X,mode)
%PACC_PREDICT Joint MAP predictions, log probabilities and optional marginals.
% The enhanced path can restrict the decision to nonempty label sets.
% logJoint and marginals always refer to the underlying normalized tree.
% PACC_predict(model,X,'paper') uses the original fitted logistic nodes.
if nargin<3, mode=model.options.mode; end
mode=validatestring(mode,{'paper','enhanced'});
enhanced=strcmp(mode,'enhanced');
if enhanced && ~isfield(model,'aux'), error('PACC:Mode','Train in enhanced mode first.'); end
validateattributes(X,{'numeric','logical'},{'2d','real','finite','ncols',model.dimension});
n=size(X,1); L=model.labels;
Y=false(n,L); logJoint=zeros(n,1);
if nargout>=3, marginals=zeros(n,L); end
if nargout>=4
    diagnostics=struct('greedy',false(n,L),'greedyLogJoint',zeros(n,1), ...
        'rawMAP',false(n,L),'logZ',zeros(n,1),'rawLogJoint',zeros(n,1));
end
step=min(model.options.batchSize,max(1,floor(2^20/sum(2.^cellfun(@numel,model.parents)))));
for start=1:step:n
    a=start:min(n,start+step-1);
    Z=pacc_scale(X(a,:),model.transform);
    T=pacc_tables(model,Z,mode);
    if nargout>=3
        [yp,lp,post,logZ]=pacc_infer(model.parents,T);
        marginals(a,:)=post;
    else
        [yp,lp]=pacc_infer(model.parents,T);
    end
    if nargout>=4
        [g,gs]=greedy(T,model.parents,model.order);
        diagnostics.greedy(a,:)=g; diagnostics.greedyLogJoint(a)=gs;
        diagnostics.rawMAP(a,:)=yp; diagnostics.rawLogJoint(a)=lp; diagnostics.logZ(a)=logZ;
    end
    if enhanced && model.allNonempty
        empty=~any(yp,2);
        if any(empty)
            reduced=cellfun(@(v)v(empty,:),T,'UniformOutput',false);
            [yp(empty,:),lp(empty)]=pacc_nonempty(model.parents,reduced);
        end
    end
    Y(a,:)=yp;
    logJoint(a)=lp;
end
end
function [G,logp]=greedy(T,parents,order)
n=size(T{1},1); G=false(n,numel(T)); logp=zeros(n,1);
for j=reshape(order,1,[])
    p=parents{j}; id=(1:n)';
    for k=1:numel(p), id=id+(n*2^(k-1))*G(:,p(k)); end
    z=reshape(T{j}(id),n,1); G(:,j)=z>=0;
    logp=logp-log1p(exp(-abs(z)));
end
end
