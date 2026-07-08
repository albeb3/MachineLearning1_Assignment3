function [predicted_class, accuracy] = compute_knn(training_mat, target_classes, test_mat, k, test_classes)
% Check the number of input arguments
if (nargin < 4 || nargin >5)
    error("Wrong numbers of input");
end
% Check the dimensions of the input matrices
[n,d] = size(training_mat);
n_new = size(target_classes,1);
[~, d_new] = size(test_mat);
%1  Checks whether the number of received arguments (nargin) is at least equal to the number of mandatory arguments.
if (n ~= n_new)
    error("The number of rows in the training set differs from the number of rows in the corresponding classes");
%2  Check that the number of columns in the second matrix matches the number of columns in the first matrix.
elseif (d ~= d_new)
    error("The number of columns in the test set differs from the number of columns in the training set");
end
%3  Check that k>0 and k<=cardinality of the training set (number of rows, denoted as 'n').
if (k < 0)
    error("K used < 0, provide a k > 0");
elseif (k > n)
    error("The value of k must be less than or equal to the cardinality of the training set");
end
% 4  Classifies the test set based on the kNN rule and returns the classification obtained .

% Compute the distances between the points in the test and training sets
distances = pdist2(test_mat, training_mat);
% Find the indices of the k shortest distances for each point in the test set
[~, index] = mink(distances, k, 2);
% Extract the target classes of the k nearest neighbors
nearest_k = target_classes(index);
% Compute the predicted class for each point in the test set
if (nargin == 4) 
predicted_class = mode(nearest_k,2);
disp("Vector containing predicted classes for test set");
disp(predicted_class);

% 5  If the test set has the optional additional column 
%    (nargin == n.mandatory + 1), it uses this as a target, calculates the 
%    error rate (number of errors / m), and returns it."

elseif (nargin == 5)
% If the true classes of the test set are provided, compute the accuracy
predicted_class = mode(nearest_k,2);
error = (test_classes == predicted_class);
error_rate = sum(error == 0) / size(error,1);
error_percent = error_rate * 100;
accuracy = 100-error_percent;
fprintf("Error percent: %f\n",error_percent);
fprintf("Accuracy percent: %f\n", accuracy);
end
end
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
