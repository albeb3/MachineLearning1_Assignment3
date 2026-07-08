%% Task 1: Obtain a data set
% I've loaded the training dataset along with the corresponding labels, 
% as well as the test dataset and its corresponding labels using the
% provided function 'load MNIST.' This function retrieves the training set
% when provided with an argument of 0 and the test set when given 
% an argument of 1."

[training_set, training_set_classes] = loadMNIST(0);
[test_set, test_set_classes] = loadMNIST(1);

%The data represent 70 000 handwritten digits in 28x28 greyscale images, 
% already split into a 60K-image training set and a 10K-image test set, 
% and are a standard benchmark for machine learning tasks.

%% Task 2: Build a kNN classifier
% I have create a Matlab funcion that takes as argument:
% a set of data, as a n x d matrix, to be used as the training set
%a corresponding column (a n x 1 matrix) of targets, i.e., class labels
%another set of data, as a m x d matrix, to be used as the test set
%an integer k
%OPTIONALLY, another set of data, as a m x 1 matrix, to be used as the test 
% set ground truth (class labels)

%The function performs the following steps:
% 1  Checks whether the number of received arguments (nargin) is at least 
%    equal to the number of mandatory arguments.
% 2  Check that the number of columns in the second matrix matches the 
%    number of columns in the first matrix.
% 3  Check that k>0 and k<=cardinality of the training set 
%    (number of rows, denoted as 'n').
% 4  Classifies the test set based on the kNN rule and returns the 
%    classification obtained .
% 5  If the test set has the optional additional column 
%    (nargin == n.mandatory + 1), it uses this as a target, calculates the 
%    error rate (number of errors / m), and returns it."

%% Task 3: Test the kNN classifier

% Define the number of classes and experiments
num_classes = size(unique(test_set_classes),1);

% Define the k values for k-NN
k_values = [1,2,3,4,5,10,15,20,30,40,50];
% Initialization of matrices for classification quality indexes
sensitivity = zeros(numel(k_values), num_classes);
specificity = zeros(numel(k_values), num_classes);
precision = zeros(numel(k_values), num_classes);
F_measure = zeros(numel(k_values), num_classes);
accuracy = zeros(numel(k_values), num_classes);

% Loop over the number of classes
for class_idx = 1:1%num_classes
    % Create binary class labels for the current class
    training_target_new = training_set_classes;
    training_target_new(training_target_new ~= class_idx) = 0;
    test_target_new = test_set_classes(1:3000, :);
    test_target_new(test_target_new ~= class_idx) = 0;

    figure
    % Loop over the k values
    for k_idx = 1:numel(k_values)
        % Compute the k-NN classifier
        [pred_class, acc] = compute_knn(training_set, training_target_new, test_set(1:3000, :), k_values(k_idx), test_target_new(1:3000, :));
        % Store the values of accuracy 
        accuracy(k_idx, class_idx) = acc; % given from compute_knn
        % Compute the confusion matrix
        c = confusionmat(test_target_new(1:3000, :), pred_class);
        subplot(2,6,k_idx)
        confusionchart(test_target_new(1:3000, :), pred_class);
        
        % Calculate classification quality indexes from confusion matrix
        
        TP = c(1, 1);%true positive
        FN = c(1, 2);%false negative
        TN = c(2, 2);%true negative
        FP = c(2, 1);%false positive      
        sensitivity(k_idx, class_idx) = TP / (TP + FN);
        specificity(k_idx, class_idx) = TN / (TN + FP);
        precision(k_idx, class_idx) = TP / (TP + FP);
        F_measure(k_idx, class_idx) = 2 * (precision(k_idx, class_idx) * sensitivity(k_idx, class_idx)) / (precision(k_idx, class_idx) + sensitivity(k_idx, class_idx));
       
       
   end 
    fprintf("Accuracy for class %d:\n", class_idx);
    disp(accuracy(:, class_idx));
    fprintf("Sensitivity for class %d:\n", class_idx);
    disp(sensitivity(:, class_idx));
    fprintf("Specificity for class %d:\n", class_idx);
    disp(specificity(:, class_idx));
    fprintf("Precision for class %d:\n", class_idx);
    disp(precision(:, class_idx));
    fprintf("F_measure for class %d:\n", class_idx);
    disp(F_measure(:, class_idx));
end


