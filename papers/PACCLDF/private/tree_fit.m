function k = tree_fit(X,Y,features)
%TREE_FIT Per-label kernel ridge on indicators of quantile decision stumps.
% This exact kernel needs a temporary N-by-N matrix for each label in turn.
k = cell(1,size(Y,2));
for j=1:numel(k)
    f = reshape(features{j},1,[]);
    k{j} = fit_one(full(double(X(:,f))),full(double(Y(:,j))),f);
end
end

function m = fit_one(A,y,f)
n = size(A,1);
m.bias = mean(y);
m.feature = [];
if isempty(f) || all(y==y(1)), return; end
% Ties stay together. Each attribute contributes seven equally weighted
% binary split decisions. The distance counts disagreeing decisions.
V = sort(A,1);
r = min(n-1,max(1,round(n*(1:7)'/8)));
cuts = .5*V(r,:)+.5*V(r+1,:);
m.feature = repmat(f,1,7);
m.cut = reshape(cuts.',1,[]);
m.Z = repmat(A,1,7)>m.cut;
m.ss = sum(m.Z,2);
Z = double(m.Z);
D = max(0,m.ss+m.ss'-2*(Z*Z')) / size(Z,2);
K = 1+.6*exp(-2*D)+.4*exp(-7*D);
K(1:n+1:end) = K(1:n+1:end)+.12;
m.alpha = K \ y;
end
