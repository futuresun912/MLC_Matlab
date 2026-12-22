function [Pre_Labels,Outputs] = CBMLC(train_data,train_target,test_data,num_cluster,model)
%CBMLC Train and dispatch one multi-label model per feature cluster.
% X is N-by-D, Y is L-by-N. Only training inputs determine the centroids.
% Labels absent from a training cluster have a fixed local score of zero.
if nargin<5, model=@CCridge; end
validateattributes(num_cluster,{'numeric'},{'real','finite','positive','integer','scalar'});
if ~isa(model,'function_handle'), error('CBMLC:Model','Specify a function handle.'); end
if isempty(train_data) || size(train_target,2)~=size(train_data,1) || ...
        size(test_data,2)~=size(train_data,2)
    error('CBMLC:Size','Expected N-by-D features, L-by-N responses and T-by-D queries.');
end
validateattributes(train_target,{'numeric','logical'},{'2d','real','binary','finite'});
validateattributes(test_data,{'numeric','logical'},{'2d','real','finite'});
X=double(train_data); Y=double(train_target); T=double(test_data);
Outputs=zeros(size(Y,1),size(T,1)); Pre_Labels=Outputs;
if isempty(Outputs) || ~nnz(Y), return; end
K=min(double(num_cluster),size(X,1));
[assignment,C]=litekmeans(X,K,'MaxIter',50);
% ||x||^2 is common to all centroids. Bound the temporary distance matrix.
norms=full(sum(C.^2,2))';
block=max(1,floor(2^20/K));
nearest=zeros(size(T,1),1);
for first=1:block:size(T,1)
    q=first:min(first+block-1,size(T,1));
    [~,nearest(q)]=min(bsxfun(@minus,norms,2*(T(q,:)*C')),[],2);
end
kind=func2str(model);
for i=1:K
    idx=find(assignment==i); q=find(nearest==i);
    if isempty(idx), continue; end
    active=find(any(Y(:,idx),2));
    if isempty(active), continue; end
    % A missing query cluster must not shift the random chain order in a
    % subsequent cluster. Consume the same draws for built-in learners.
    skip=isempty(q);
    if skip && ~any(strcmp(kind,{'CCridge','EnMLC','EMLC','metaCC','DR'})), continue; end
    A=X(idx,:); B=Y(active,idx);
    if skip, Q=A(1,:); else, Q=T(q,:); end
    switch kind
        case 'EnMLC'
            [h,s]=model(A,B,Q,[.8 .8 1],5,@CCridge);
        case 'EMLC'
            [h,s]=model(A,B,Q,3,@CCridge);
        case 'DR'
            [h,s]=CC_DR(A,B,Q,'OPLS');
        otherwise
            [h,s]=model(A,B,Q);
    end
    if ~skip
        Pre_Labels(active,q)=h;
        Outputs(active,q)=s;
    end
end
end
