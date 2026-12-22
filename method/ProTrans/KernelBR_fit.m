function [model,diagnostics]=KernelBR_fit(X,Y,maxCenters,lambda)
%KERNELBR_FIT Fit a reusable nonlinear binary relevance model.
%   model=KernelBR_fit(X,Y) takes N-by-D predictors and binary L-by-N labels.
%   maxCenters (768) caps landmarks. lambda (.18) is the ridge penalty.
%   [model,d] also returns landmark indices, the smoother diagonal and
%   training-only calibration diagnostics. No training responses are
%   required at prediction time. See also KernelBR_predict, KernelBR.
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty'});
if issparse(X)
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
validateattributes(Y,{'numeric','logical'},{'real','2d','nonempty','binary','ncols',size(X,1)});
if nargin<3, maxCenters=768; end
if nargin<4, lambda=.18; end
validateattributes(maxCenters,{'numeric'},{'real','scalar','integer','positive','finite'});
validateattributes(lambda,{'numeric'},{'real','scalar','finite','positive'});
lambda=double(lambda);
X=double(X); Y=double(Y);
n=size(X,1); r=min(n,double(maxCenters));
if r<n
    % Restore the calling stream even if the fit is interrupted.
    state=rng; cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
    rng(1,'twister'); rows=randperm(n,r);
else
    rows=1:n;
end
% Check the training representation without additional dense copies.
binary=nnz(X)==nnz(X==1);
model=struct('width',size(X,2),'binary',binary);
if ~binary
    mu=full(mean(X,1)); scale=full(std(X,0,1));
    keep=scale>0;
    model.columns=find(keep);
    model.mu=mu(keep);
    model.scale=scale(keep)*sqrt(nnz(keep));
end
% Limit dense feature, score and kernel blocks. Sparsely represented
% inputs may have more columns than would fit a dense query block.
step=max(1,floor(2^20/max(r,size(Y,1))));
if ~binary, step=min(step,max(1,floor(2^22/max(1,numel(model.columns))))); end
model.step=step;
[G,model]=kernelbr_block(model,X(rows,:),n==r);
% All training rows are landmarks on small datasets. Reuse this exact Gram.
reuse=(n==r && n<=step);
if reuse, trainingGram=G; end
% A small diagonal shift keeps duplicate landmarks numerically safe.
G(1:r+1:end)=G(1:r+1:end)+1e-8;
R=chol((G+G')/2,'lower'); clear G
% Accumulate normal equations in blocks. Never store an N-by-N smoother.
A=lambda*eye(r); B=zeros(r,size(Y,1));
% Cache up to 64 MiB of whitened feature blocks for calibration. Retain
% the stable two-stage Cholesky solve even if landmarks nearly coincide.
cache=cell(1,min(ceil(n/step),floor(2^23/(r*step))));
for first=1:step:n
    q=first:min(first+step-1,n);
    if reuse
        F=R\trainingGram; clear trainingGram
    else
        F=R\kernelbr_block(model,X(q,:));
    end
    A=A+F*F'; B=B+F*Y(:,q)';
    block=(first-1)/step+1;
    if block<=numel(cache), cache{block}=F; end
end
U=chol(A,'lower'); W=U'\(U\B); clear A B
% Fold whitening into the coefficients once, independently of test batches.
testWeights=R'\W;
% Leave-one-response-out scores for this fixed training feature map.
% With h_i the smoother diagonal, prediction without i is
% (fitted_i - h_i y_i)/(1-h_i). No test label or test statistic is used.
grid=.05:.025:.55;
tp=zeros(size(grid)); predicted=tp;
if nargout>1, leverages=zeros(n,1); end
for first=1:step:n
    q=first:min(first+step-1,n);
    block=(first-1)/step+1;
    if block<=numel(cache)
        F=cache{block}; cache{block}=[];
    else
        % For all remaining blocks use raw kernel columns K. For these,
        % U\(R\K) = (R*U)\K. Both factors are lower triangular.
        if block==numel(cache)+1
            U=R*U;
            W=testWeights;
        end
        F=kernelbr_block(model,X(q,:));
    end
    h=sum((U\F).^2,1);
    if nargout>1, leverages(q)=h(:); end
    labels=full(Y(:,q));
    z=bsxfun(@rdivide,W'*F-bsxfun(@times,h,labels),max(eps,1-h));
    % histc groups all candidates in one pass. The final bin is +Inf.
    bins=[grid Inf];
    positive=logical(labels);
    if any(positive(:))
        pos=histc(z(positive),bins); %#ok<HISTC>
    else
        pos=zeros(size(bins));
    end
    total=histc(z(:),bins); %#ok<HISTC>
    tp=tp+reshape(pos(1:end-1),1,[]);
    predicted=predicted+reshape(total(1:end-1),1,[]);
end
tp=fliplr(cumsum(fliplr(tp))); predicted=fliplr(cumsum(fliplr(predicted)));
micro=2*tp./max(1,nnz(Y)+predicted);
best=find(micro==max(micro),1,'last');
cut=grid(best);
model.weights=testWeights;
model.threshold=cut;
model.active=any(Y,2);
model.constantOne=all(Y,2);
model.nonempty=all(any(Y,1));
if nargout>1
    diagnostics=struct('centers',rows,'threshold',cut,'leverage',leverages,...
        'thresholds',grid,'looMicro',micro,'nonempty',model.nonempty);
end
end
