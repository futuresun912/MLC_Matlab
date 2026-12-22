function [Yt,q] = CLMLC_local(X,Y,Xt,n,grouping)
%CLMLC_LOCAL Fit a ridge classifier chain over local groups of label rows.
%   Yt = CLMLC_local(X,Y,Xt,n) retains the original k-means interface.
if nargin<5, grouping = 'kmeans'; end
Y = full(double(Y));
L = size(Y,1);
q.constant = all(Y==1,2);
q.order = zeros(L,2);
q.ends = [];
q.weights = {};
Yt = zeros(L,size(Xt,1));
if L==0, return; end
k = ceil(L/n);
spectral = strcmp(grouping,'spectral');
if k==1 || (~spectral && L<6)
    group = ones(L,1);
elseif spectral
    B = Y*Y';
    count = diag(B);
    centers = (Y*X)./max(1,count);
    s = sum(centers.^2,2);
    dist = max(0,s+s'-2*(centers*centers'));
    A = 0.5*(B./max(1,count+count'-B)+exp(-dist));
    degree = 1./sqrt(sum(A,2));
    S = (degree*degree').*A;
    [V,D] = eig((S+S')/2);
    [~,idx] = sort(diag(D),'descend');
    group = cl_kmeans(degree.*V(:,idx(1:k)),k);
else
    group = cl_kmeans(Y,k);
end
q.ends = cumsum(accumarray(group,1));
start = 1;
for j=1:numel(q.ends)
    ids = find(group==j);
    rows = start:q.ends(j);
    q.order(rows,1) = ids(randperm(numel(ids)));
    if numel(ids)>1 && (spectral || (L>=6 && numel(ids)>2))
        q.order(rows,2) = ids(randperm(numel(ids)));
    else
        q.order(rows,2) = q.order(rows,1);
    end
    start = q.ends(j)+1;
end
% In a fixed chain every prefix ridge problem is a leading submatrix
% of one regularized Gram matrix. A triangular solve obtains all fits.
A = [ones(size(X,1),1),X,Y'];
G = A'*A;
G(1:size(G,1)+1:end) = G(1:size(G,1)+1:end)+0.1;
q.weights{1} = chain(G,q.order(:,1));
if ~isequal(q.order(:,1),q.order(:,2))
    q.weights{2} = chain(G,q.order(:,2));
end
if ~isempty(Xt), Yt = cl_apply(q,Xt); end
end

function W = chain(G,order)
L = numel(order);
p = size(G,1)-L;
ix = [1:p,p+order'];
R = chol(G(ix,ix));
% For target j the right-hand side is R(1:j-1,j), padded by zeros.
W = zeros(p+L,L);
W(ix,order) = R\triu(R(:,p+1:end),1-p);
end
