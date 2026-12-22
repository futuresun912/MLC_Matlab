function Pre_Labels = LPridge(train_data,train_target,test_data)
%LPRIDGE Label powerset ridge regression within up to four label groups.
%   Fit one indicator per observed training pattern and choose the highest
%   scoring pattern. No integer bit encoding or 2^L table is required.
validateattributes(train_target,{'numeric','logical'},{'real','2d','binary'});
L = size(train_target,1);
n = size(test_data,1);
N = size(train_data,1);
if N == 0 || size(train_target,2) ~= N || size(train_data,2) ~= size(test_data,2)
    error('MLC:Size','Incompatible training, label or test matrix sizes.');
end
Pre_Labels = zeros(L,n);
if L == 0 || n == 0, return; end
Y = double(train_target);
groups = litekmeans(Y,min(L,4));
for c = unique(groups(:))'
    J = find(groups == c);
    [patterns,~,id] = unique(full(Y(J,:)'),'rows');
    % Sparse one-hot encoding uses N nonzeros even for N unique patterns.
    K = size(patterns,1);
    indicator = sparse((1:N)',id,ones(N,1),N,K);
    W = ridgereg(indicator,train_data,0.1);
    % Bound the test-score workspace when many patterns were observed.
    width = max(1,floor(1e6/K));
    for i = 1:width:n
        test = i:min(i+width-1,n);
        scores = bsxfun(@plus,double(test_data(test,:))*W(2:end,:),W(1,:));
        [~,best] = max(scores,[],2);
        Pre_Labels(J,test) = patterns(best,:)';
    end
end
end
