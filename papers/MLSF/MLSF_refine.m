function R=MLSF_refine(model,X,Y,Xt,S,mode)
%MLSF_REFINE Optional nearest-neighbor ranking for nonnegative text weights.
%   [P,S] = MLSF_predict(model,Xt);
%   R = MLSF_refine(model,X,Y,Xt,S);
%   R = MLSF_refine(model,X,Y,Xt,S,'compact');
% The optional compact mode keeps the training mask sparse and densifies
% one query tile (up to 8 MiB, or one row if larger). The default mode
% 'standard' may densify the training matrix. Both compute exact top-k.
% X (N by D) and Y (L by N) must be the training examples and their
% binary labels only. S is the uncalibrated L by Ntest score matrix.
% Each meta-label uses its own selected features for both cosine norms
% and similarities. Blend 40% label votes from the 32 nearest rows,
% weighted by cosine^8. Ties prefer earlier training rows. With no
% positive similarity, keep the original scores. No training data is
% stored in the model. This optional ranking step does not change P.
if nargin<6, mode='standard'; end
mode=validatestring(mode,{'standard','compact'});
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty'});
[n,d]=size(X);
validateattributes(Xt,{'numeric','logical'},{'real','2d','ncols',d});
validateattributes(Y,{'numeric','logical'},{'real','2d','binary','ncols',n,'nonempty'});
L=size(Y,1);
m=size(Xt,1);
validateattributes(S,{'numeric'},{'real','finite','size',[L m]});
validateattributes(nonzeros(X),{'numeric','logical'},{'finite','nonnegative'});
validateattributes(nonzeros(Xt),{'numeric','logical'},{'finite','nonnegative'});
if ~isstruct(model) || ~isscalar(model) || ~isfield(model,'features') || ...
        ~iscell(model.features) || ~isfield(model,'membership') || ...
        (isfield(model,'dimension') && model.dimension~=d)
    error('MLSF:RefineModel','Use the training model for these columns.');
end
K=numel(model.features);
validateattributes(model.membership,{'numeric'},{'integer','vector','numel',L,'>=',1,'<=',K});
R=full(double(S));
if m==0, return; end
% Bound a dense similarity tile at 32 MiB for up to 2^22 training rows.
width=max(1,min(512,floor(2^22/n)));
k=min(32,n);
for g=1:K
    cols=model.features{g};
    labels=find(model.membership==g);
    if isempty(cols) || isempty(labels), continue; end
    validateattributes(cols,{'numeric'},{'integer','vector','>=',1,'<=',d});
    if numel(unique(cols))~=numel(cols)
        error('MLSF:RefineMask','Each selected feature must appear once.');
    end
    A=unit_root(X(:,cols));
    B=unit_root(Xt(:,cols))';
    T=full(double(Y(labels,:)));
    % Octave sparse-sparse products can spend most of their time creating
    % a nearly dense result. Limit the dense left operand to 192 MiB.
    compact=strcmp(mode,'compact') && issparse(A);
    tile=width;
    if compact
        A=A';
        tile=min(tile,max(1,floor(2^20/numel(cols))));
    elseif issparse(A) && numel(A)<=24*2^20 && nnz(A)>.0125*numel(A)
        A=full(A);
    end
    for first=1:tile:m
        j=first:min(m,first+tile-1);
        if compact
            C=(full(B(:,j)')*A)';
        else
            C=full(A*B(:,j));
        end
        W=votes(C,k);
        z=full(sum(W,1));
        use=z>0;
        if any(use)
            spot=j(use);
            R(labels,spot)=.6*R(labels,spot)+.4*(T*W(:,use))./z(use);
        end
    end
    clear A B C W
end
end

function Z=unit_root(X)
X=double(X);
r=full(sum(X,2));
if any(~isfinite(r))
    error('MLSF:RefineMagnitude','Rescale text weights to avoid overflow.');
end
r(r==0)=1;
if issparse(X)
    n=size(X,1);
    Z=spdiags(1./sqrt(r),0,n,n)*spfun(@sqrt,X);
    % A singleton must be a unit vector even with reciprocal rounding.
    one=full(sum(spones(X),2))==1;
    if any(one), Z(one,:)=spones(X(one,:)); end
else
    Z=sqrt(X)./sqrt(r);
end
end

function W=votes(C,k)
[n,b]=size(C);
if k==n
    W=sparse(C.^8);
elseif exist('nth_element','builtin')
    % Octave supplies values, not row indices. Keep every strict hit,
    % then fill the remaining slots from the first tied rows in each tile.
    cut=nth_element(C,n-k+1,1);
    sel=C>cut;
    left=k-sum(sel,1);
    [ii,jj]=find(sel);
    [i,j]=find((C==cut) & C>0);
    if ~isempty(i)
        i=i(:);j=j(:);
        start=cumsum(accumarray(j,1,[b,1]));
        offset=[0;start(1:end-1)];
        limit=left(:);
        keep=(1:numel(i))'<=offset(j)+limit(j);
        ii=[ii(:);i(keep)];
        jj=[jj(:);j(keep)];
    end
    values=C(ii+n*(jj-1));
    W=sparse(ii,jj,values.^8,n,b);
else
    [V,I]=maxk(C,k,1);
    J=repmat(1:b,k,1);
    W=sparse(I(:),J(:),V(:).^8,n,b);
end
end
