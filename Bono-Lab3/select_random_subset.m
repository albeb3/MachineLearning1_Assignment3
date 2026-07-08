function [subset_matrix, subset_classes] = select_random_subset(data_set, data_classes, subset_percentage)
[rows,col] = size(data_set);
% Calculate the number of rows to include in the subset
m = subset_percentage * rows;
m = round(m);
% Generate a vector of random indices
allIndices = randperm(rows);
% Select the m rows to extract 
randomSubset = allIndices(1:m);
% Select the remaining rows
%allIndices_new = allIndices(m+1:rows);
% Extract the subset and the remaining data
subset_matrix = data_set(randomSubset,:);
subset_classes = data_classes(randomSubset,:);
%remaining_mat = data_set(allIndices_new,:);
end