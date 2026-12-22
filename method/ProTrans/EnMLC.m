function [Pre_Labels,Outputs] = EnMLC(train_data,train_target,test_data,percent,m,model)
%ENMLC Average votes on subsamples of features, labels and examples.
%   Percent is a fraction or three fractions in that order. Labels missed
%   by all members use their training prevalence, avoiding undefined votes.
validateattributes(m,{'numeric'},{'real','scalar','integer','positive','finite'});
validateattributes(percent,{'numeric'},{'vector','real','finite','positive','<=',1});
if ~ismember(numel(percent),[1 3])
    error('MLC:Percent','Pass one sampling fraction or a vector of three.');
end
[N,D] = size(train_data);
L = size(train_target,1);
if N < 1 || size(train_target,2) ~= N || size(test_data,2) ~= D
    error('MLC:Size','Incompatible training, label or test matrix sizes.');
end
count = zeros(L,1);
Outputs = zeros(L,size(test_data,1));
if L == 0 || isempty(Outputs), Pre_Labels = Outputs; return; end
k = max(1,round([D L N].*double(percent(:)')));
k(1) = min(k(1),D);
for i = 1:double(m)
    cols = randperm(D);
    cols = cols(1:k(1));
    labels = randperm(L);
    labels = labels(1:k(2));
    rows = randperm(N);
    rows = rows(1:k(3));
    H = model(train_data(rows,cols),train_target(labels,rows),test_data(:,cols));
    Outputs(labels,:) = Outputs(labels,:) + double(H);
    count(labels) = count(labels) + 1;
end
Outputs = bsxfun(@rdivide,Outputs,max(count,1));
miss = count == 0;
if any(miss)
    prior = mean(double(train_target(miss,:)),2);
    Outputs(miss,:) = repmat(prior,1,size(Outputs,2));
end
Pre_Labels = round(Outputs);
end
