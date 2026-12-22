function top = cl_top(model,scores,route)
%CL_TOP For nonempty training sets, restrict fallback to local labels.
top = zeros(1,numel(route));
for k=unique(route)'
    cols = route==k;
    active = model.local{k}.active;
    [~,index] = max(scores(active,cols),[],1);
    top(cols) = active(index);
end
end
