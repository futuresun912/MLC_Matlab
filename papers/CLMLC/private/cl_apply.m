function [Y,scores] = cl_apply(q,X)
%CL_APPLY Sequential predictions use voted decisions from earlier groups.
L = numel(q.constant);
N = size(X,1);
p = size(X,2)+1;
Y = zeros(L,N);
scores = zeros(L,N);
F = [ones(N,1),X];
start = 1;
for g=1:numel(q.ends)
    rows = start:q.ends(g);
    group = q.order(rows,1);
    prior = q.order(1:start-1,1);
    for h=1:numel(q.weights)
        order = q.order(rows,h);
        W = q.weights{h};
        z = W(1:p,order)'*F';
        if ~isempty(prior)
            z = z+W(p+prior,order)'*Y(prior,:);
        end
        for i=1:numel(order)-1
            z(i+1:end,:) = z(i+1:end,:) + ...
                W(p+order(i),order(i+1:end))'*(z(i,:)>=0.5);
        end
        if h==1
            scores(order,:) = z;
        else
            % Rounding the mean of two binary predictions votes positive
            % on ties, equivalent to thresholding the maximum ridge score.
            scores(order,:) = max(scores(order,:),z);
        end
    end
    Y(group,:) = scores(group,:)>=0.5;
    start = q.ends(g)+1;
end
end
