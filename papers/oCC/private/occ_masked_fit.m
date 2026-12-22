function q = occ_masked_fit(q,X,Y,o,H,mu,active,pilot,thin,small)
% A training-only pilot ranks features after accounting for correlated
% inputs. The pilot never contributes to predictions. Refit each node on
% its own columns and earlier labels only.
[n,d]=size(X);
L=size(Y,2);
M=q.featureBudget;
hdiag=full(diag(H));
v=max(0,hdiag(1:d));
sparseTarget=o.nodeMargin && small && nnz(X)<=.025*n*d && all(any(Y,2));
cosine=o.maskCosine && sparseTarget && M<=512;
C=o.C;
if o.v11 && ~cosine && sparseTarget && ~o.subspaceEnsemble
    % For underdetermined sparse fits, reduce the effective strength
    % of each example as the available feature-to-sample ratio grows.
    C=C*max(.25,min(1,n/d));
end
penalty=max(.25,.14*sum(v)/n)/C;
q.ridgeRanking=pilot;
if pilot
    A=full(H(active,active));
    A(1:size(A,1)+1:end)=A(1:size(A,1)+1:end)+4*penalty;
    R=chol(A);
    w=R\(R'\full(H(active,d+1:end)));
    relevance=abs(w).*sqrt(v(active)+penalty);
    [~,rank]=sort(relevance,1,'descend');
    clear w relevance A R
    for j=q.order
        if q.prior(j)>0 && q.prior(j)<1
            q.features{j}=reshape(active(rank(1:M,j)),1,[]);
        end
    end
end
W=zeros(d,L);
q.maskMarginUsed=false(1,L);
q.maskMarginIterations=zeros(1,L);
q.maskMarginAttempted=sparseTarget;
% Stronger direct shrinkage guards against chance matches on sparse
% indicator data. Penalize parent effects to reduce error propagation.
if thin && ~small, penalty = 3*penalty; end
diagId=1:size(H,1)+1:numel(H);
% The V7 margin solver shares unpenalized feature counts with the
% ridge fit. Preserve the original centered matrix until it is done.
cache=o.v7 && sparseTarget && M<280 && M<n && n<=2^24;
if ~cache
    H(diagId)=H(diagId)+[penalty*ones(1,d) 15*max(1,penalty)*ones(1,L)];
end
% An all-zero training column has zero covariance with every target,
% zero optimum under either penalty and no influence on the bias.
% Preserve the original masks and scatter zero coefficients on return.
omit=o.v7 && (M<280 || ~sparseTarget) && any(mu(1:d)==0);
octaveFast=o.v7 && exist('OCTAVE_VERSION','builtin');
first=[];
q.weight=.08*ones(L,1);
if cosine
    q.cosineWeight=spalloc(d,L,M*L);
    q.cosineMask=spalloc(d,L,M*L);
    q.cosineRadius=ones(1,L);
end
for j=q.order
    if q.prior(j)==0 || q.prior(j)==1, continue; end
    f=q.features{j};
    if o.v12 && ~sparseTarget && M<d
        % A small minority class cannot reliably identify a wide mask.
        % Use the strongest ranked inputs, never an arbitrary prefix
        % of an unranked full-feature request.
        minority=round(n*min(q.prior(j),1-q.prior(j)));
        scaleM=48;
        % Most masks in a multi-positive problem are learned from
        % imbalanced targets. Use a smaller support-scaled cap, with
        % more room for the full chain than a subspace member.
        if o.v13 && ~small, scaleM=24-4*double(o.subspaceEnsemble); end
        limit=ceil(scaleM*sqrt(minority));
        if limit<numel(f)
            f=f(1:limit);
            q.features{j}=f;
        end
    end
    if omit, f=f(mu(f)>0); end
    width=numel(f);
    a=q.parents{j};
    id=[f d+a];
    z=full(H(id,d+j));
    G=full(H(id,id));
    if cache
        % Reconstruct A'*A for the masked binary design including bias.
        % Rounding restores integer counts after undoing centering.
        u=reshape(mu(f),1,[]);
        first=round([G(1:width,1:width)+n*(u'*u) n*u'; n*u n]);
        k=numel(id);
        reg=[penalty*ones(1,width) 15*max(1,penalty)*ones(1,numel(a))];
        G(1:k+1:end)=G(1:k+1:end)+reg;
    end
    if isempty(id)
        w=zeros(0,1);
    elseif octaveFast
        % Centered covariance with strictly positive diagonal regularization.
        w=matrix_type(G,'positive definite')\z;
    else
        R=chol(G);
        w=R\(R'\z);
    end
    % Regularized explained variation is a proxy for chain usefulness.
    % The floor also gives constant labels a positive ensemble weight.
    q.weight(j)=.08+max(0,w'*z)/(n*q.prior(j)*(1-q.prior(j)));
    if width>0, W(f,j)=w(1:width); end
    q.effects{j}=w(width+1:end);
    if ~isempty(id), q.bias(j)=q.prior(j)-mu(id)*w; end
    if cosine && width>0
        % Length normalization is local to this node. Add the mean
        % training length to damp amplification of near-empty rows.
        % The primal ridge solution keeps only masked coefficients.
        B=sparse(X(:,f));
        r=max(1,sum(mu(f)));
        B=spdiags(sqrt(2*r./(r+full(sum(B.^2,2)))),0,n,n)*B;
        G=full(B'*B);
        G(1:width+1:end)=G(1:width+1:end)+penalty;
        R=chol(G);
        t=R\(R'\(B'*Y(:,j)));
        q.cosineWeight(f,j)=.3*t;
        q.cosineMask(f,j)=1;
        q.cosineRadius(j)=r;
    end
    if sparseTarget
        if o.v11 && ~cosine && o.subspaceEnsemble && width>0
            % Reduce penalties for infrequent indicators using a
            % smoothed inverse document frequency. Preserve the original
            % masks and fold the rescaling into the deployed coefficients.
            B=X(:,f);
            idf=log((n+1)./(1+n*reshape(mu(f),[],1)));
            scale=max(.5,min(2,idf/max(eps,mean(idf))));
            if issparse(B)
                B=B*spdiags(scale,0,width,width);
            else
                B=B.*scale';
            end
            gram=first;
            if ~isempty(gram)
                t=[scale;1];
                gram=gram.*(t*t');
            end
            [u,b,info]=occ_svm(B,Y(:,j),C,o.maxIter,o.tol,gram);
            u=scale.*u;
        else
            [u,b,info]=occ_svm(X(:,f),Y(:,j),C,o.maxIter,o.tol,first);
        end
        % Use the same mask for direct squared-hinge coefficients. Fold
        % the affine margin into the ridge weights and retain no samples.
        q.maskMarginIterations(j)=info.iterations;
        q.maskMarginUsed(j)=info.converged;
        if info.converged
            if width>0, W(f,j)=.3*W(f,j)+.35*u; end
            q.bias(j)=.3*q.bias(j)+.35*(1+b);
            q.effects{j}=.3*q.effects{j};
        end
    end
    if cosine && width>0
        W(f,j)=.7*W(f,j);
        q.bias(j)=.7*q.bias(j);
        q.effects{j}=.7*q.effects{j};
    end
end
if o.v12 && sparseTarget && o.subspaceEnsemble
    % Give more weight to members that recover a near-singleton
    % response well despite having access to only some indicators.
    q.weight=q.weight.^2;
end
if o.v12 && ~sparseTarget && ~thin && (~o.v13 || small || mean(q.prior)<=.04)
    % Normalize the affine response by the observed row length *inside*
    % the node's mask. Only nonzero direct coefficients contribute.
    % Store one scalar per node. Recover its support from W at prediction.
    q.meanLength=max(1,mu(1:d)*double(W~=0));
end
q.W=W;
if o.v13 && small && ~thin && M<d && nnz(Y)<.04*numel(Y) && ~all(any(Y,2))
    q=occ_text_v13(q,X,Y);
end
end
