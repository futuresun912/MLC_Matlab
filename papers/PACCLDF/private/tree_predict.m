function P = tree_predict(k,X)
%TREE_PREDICT Score each label using only its own quantile-stump inputs.
n = size(X,1);
P = zeros(n,numel(k));
for j=1:numel(k)
    m = k{j};
    if isempty(m.feature)
        P(:,j) = m.bias;
        continue
    end
    A = double(m.Z);
    for start=1:512:n
        rows = start:min(start+511,n);
        Z = double(full(X(rows,m.feature))>m.cut);
        D = max(0,sum(Z,2)+m.ss'-2*(Z*A')) / size(Z,2);
        s = (1+.6*exp(-2*D)+.4*exp(-7*D))*m.alpha;
        P(rows,j) = max(0,min(1,s));
    end
end
end
