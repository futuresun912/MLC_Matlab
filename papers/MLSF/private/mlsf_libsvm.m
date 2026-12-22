function q = mlsf_libsvm(X,Y)
% Optional compatibility backend. LIBSVM is installed separately.
q.order = randperm(size(Y,2));
q.nodes = cell(1,size(Y,2));
for j=q.order
    y = Y(:,j);
    if all(y==y(1)) || isempty(X)
        q.nodes{j} = double(mean(y)>=.5);
    else
        q.nodes{j} = svmtrain(y,X,'-t 0 -q');
    end
    X = [X y]; %#ok<AGROW>
end
end
