function [acc,prec,rec,f1]=ExampleBasedMeasure(test_targets,predict_targets)
% Average Jaccard, precision, recall and F1. Undefined ratios count as zero.
[acc,prec,rec,f1]=mlc_average(test_targets,predict_targets,1);
end
