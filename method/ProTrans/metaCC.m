function [Pre_Labels,Outputs] = metaCC(train_data,train_target,test_data)
%METACC Chain of label groups with one shared ridge fit.
%   Each group conditions on the previous groups' final binary predictions.
%   One- and two-label groups return ridge scores. Larger groups return
%   vote fractions from two chains, retaining the original output contract.
L = size(train_target,1);
if L < 6
    [Pre_Labels,Outputs] = CCridge(train_data,train_target,test_data);
    return
end
[B,S] = ccridge_base(train_data,train_target,test_data,0.1);
group = litekmeans(double(train_target),ceil(L/5));
% Stable order preserves the original label order inside each group.
[sorted,order] = sort(group(:));
start = [1; find(diff(sorted))+1; L+1];
R = chol(S(order,order));
n = size(test_data,1);
Pre_Labels = zeros(L,n);
Outputs = zeros(L,n);
E = zeros(n,L);
for g = 1:numel(start)-1
    J = start(g):start(g+1)-1;
    labels = order(J);
    % The diagonal block of the full triangular factor is precisely the
    % factor after regressing out X and all earlier groups.
    prev = 1:start(g)-1;
    Q = B(:,labels) + E(:,prev)*R(prev,J);
    T = R(J,J);
    width = numel(J);
    if width == 1
        scores = Q';
        H = double(scores >= 0.5);
    elseif width == 2
        [H,scores] = ccridge_decode(Q,T'*T,randperm(width));
    else
        sub = T'*T;
        scores = (ccridge_decode(Q,sub,randperm(width)) + ...
                  ccridge_decode(Q,sub,randperm(width)))/2;
        H = round(scores);
    end
    if n > 0
        Pre_Labels(labels,:) = H;
        Outputs(labels,:) = scores;
        E(:,J) = (H' - Q)/T;
    end
end
end
