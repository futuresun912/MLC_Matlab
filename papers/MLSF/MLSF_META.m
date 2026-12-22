function [m,joint] = MLSF_META(X,Y,alpha,epsilon,K)
%MLSF_META Group the rows of a binary L-by-N label matrix into K meta-labels.
% X is N-by-D. The returned L-by-1 vector uses all group IDs from 1 to K.
% The affinity uses the released Euclidean kernel and inclusive threshold.
% An optional second output reuses the L-by-D label-feature sums when
% the centroid term is evaluated. Otherwise it returns [].
% No Statistics and Machine Learning Toolbox or random state is required.
validateattributes(X,{'numeric','logical'},{'2d','real','nonempty'});
if issparse(X)
    % Implicit entries are zero. Avoid materializing a dense finite mask.
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
validateattributes(Y,{'numeric','logical'},{'2d','nonempty','binary','ncols',size(X,1)});
L = size(Y,1);
validateattributes(K,{'numeric'},{'scalar','real','integer','>=',1,'<=',L});
validateattributes(alpha,{'numeric'},{'scalar','real','>=',0,'<=',1});
validateattributes(epsilon,{'numeric'},{'scalar','real','>=',0,'<=',1});
K = double(K);
joint = [];
if K==1, m = ones(L,1); return; end
if K==L, m = (1:L)'; return; end

% A label with no positives has no centroid. Keep it out of the graph.
Y = double(Y);
support = full(sum(Y,2));
ids = find(support>0);
B = Y(ids,:);
count = support(ids);
overlap = full(B*B');
A = double(alpha) * (overlap ./ (count+count'-overlap));
if alpha<1
    sums = full(B*double(X));
    if nargout>1
        if numel(ids)==L
            joint = sums;
        else
            joint = zeros(L,size(X,2));
            joint(ids,:) = sums;
        end
    end
    centers = sums ./ count;
    clear sums
    % Centering leaves Euclidean distances unchanged and reduces cancellation.
    centers = centers - mean(centers,1);
    ss = sum(centers.^2,2);
    dist2 = max(0,ss+ss'-2*(centers*centers'));
    A = A + (1-double(alpha))*exp(-sqrt(dist2));
end
A(1:size(A,1)+1:end) = 0;
A(A<double(epsilon)) = 0;
degree = sum(A,2);
keep = degree>0;
active = ids(keep);
m = zeros(L,1);
if numel(active)<=K
    m(active) = (1:numel(active))';
else
    d = sqrt(degree(keep));
    S = A(keep,keep) ./ (d*d');
    % For the benchmarks the label graph is small. A symmetric full solve
    % avoids random starts and selects largest algebraic eigenvalues.
    [U,E] = eig((S+S')/2);
    [~,order] = sort(diag(E),'descend');
    U = U(:,order(1:K));
    len = sqrt(sum(U.^2,2));
    keep = len>sqrt(eps);
    U = U(keep,:) ./ len(keep);
    m(active(keep)) = partition_rows(U,K);
end

% Isolates (including zero embedding rows) fill empty groups first, then
% go to the smallest group. This also handles a graph without any edges.
sizes = accumarray(m(m>0),1,[K 1]);
for i = find(m==0)'
    [~,j] = min(sizes);
    m(i) = j;
    sizes(j) = sizes(j)+1;
end
end

function id = partition_rows(U,k)
% Deterministic farthest-first seeds followed by at most 20 Lloyd steps.
n = size(U,1);
if n<=k, id = (1:n)'; return; end
C = zeros(k,size(U,2));
dist = inf(n,1);
next = 1;
for j = 1:k
    C(j,:) = U(next,:);
    dist = min(dist,sum((U-C(j,:)).^2,2));
    dist(next) = -inf;
    [~,next] = max(dist);
end
id = zeros(n,1);
for iter = 1:20
    prev = id;
    [loss,id] = min(sum(C.^2,2)'-2*(U*C'),[],2);
    sizes = accumarray(id,1,[k 1]);
    % Split a populated group if identical points leave a centroid unused.
    for j = find(sizes==0)'
        loss(sizes(id)==1) = -inf;
        [~,i] = max(loss);
        sizes(id(i)) = sizes(id(i))-1;
        id(i) = j;
        sizes(j) = 1;
    end
    if isequal(id,prev), break; end
    C = (sparse(id,1:n,1,k,n)*U) ./ sizes;
end
end
