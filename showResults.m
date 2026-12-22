% Compare CC, CBMLC and CLMLC using identical folds at every cluster count.
% Use a new dataset name here to repeat the sweep on another input.
dataset='tmc2007'; x_axis=2:12;
opts=struct('seed',1,'folds',3,'maxRows',6000,'verbose',false);
opts.methods={'CC'};
[cc,ccSE]=mlc_benchmark(dataset,opts);
Final_mean=zeros(4,3,numel(x_axis)); Final_std=Final_mean;
opts.methods={'CBMLC','CLMLC'};
for j=1:numel(x_axis)
    opts.clusters=x_axis(j);
    [mu,se]=mlc_benchmark(dataset,opts);
    Final_mean(:,:,j)=[cc([1:3 5]) mu([1:3 5],:)];
    Final_std(:,:,j)=[ccSE([1:3 5]) se([1:3 5],:)];
    fprintf('k=%2d   CC %.4f   CBMLC %.4f   CLMLC %.4f   (micro F1)\n',...
        x_axis(j),cc(5),mu(5,1),mu(5,2));
end
if ~exist('OCTAVE_VERSION','builtin') || ~isempty(available_graphics_toolkits())
    metric_str={'Seconds','Exact match','Hamming score','Micro F1'};
    figure;
    for j=1:4
        subplot(2,2,j);
        plot(x_axis,squeeze(Final_mean(j,:,:))','-o');
        title(metric_str{j}); xlabel('Clusters'); legend('CC','CBMLC','CLMLC');
    end
end
