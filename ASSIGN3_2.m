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
num_classes = 10;
num_of_experiment = 5;
% Define the k values for k-NN
k_values = [1,2,3,4,5,10,15,20,30,40,50];
% Initialize row and column names for the results table
rowNames = cell(num_classes, 1);
for i = 1:num_classes
    rowNames{i} = ['Class = ', num2str(i)];
end
colNames = cell(size(k_values,2), 1);
for i = 1:size(k_values,2)
    colNames{i} = ['K = ', num2str(k_values(i))];
end
% Initialize the results matrix and quality indexes cell array
results = zeros(num_classes, size(k_values, 2));
quality_indexes = cell(num_of_experiment, num_classes); % Now we use only one cell array for the tables
rif = 0;
% Loop over the number of experiments
for k = 1:num_of_experiment
    % Select a random subset of the training set
    [subset_training_set,subset_training_classes] = select_random_subset(training_set,training_set_classes,0.05);
    % Loop over the number of classes
    for i = 1:num_classes
        % Create binary class labels for the current class
        training_target_new = subset_training_classes;
        training_target_new(training_target_new ~= i) = 0;
        test_target_new = test_set_classes(1:3000, :);
        test_target_new(test_target_new ~= i) = 0;
        % Initialize an array of empty tables
        quality_indexes{k,i} = table();
        % Create a new figure for each class if used in orther to plot only
        % 10 * 11 confusion matrices
        if (rif == 0)
            figure
        end
        % Loop over the k values
        for j = 1:size(k_values, 2)
            % Compute the k-NN classifier
            [pred_class, acc] = compute_knn(subset_training_set, training_target_new, test_set(1:3000, :), k_values(j), test_target_new(1:3000, :));
            % Store the accuracy in the results matrix
            results(i, j) = acc;
            % Compute the confusion matrix
            c = confusionmat(test_target_new(1:3000, :), pred_class);
            subplot(2,6,j)
            confusionchart(test_target_new(1:3000, :), pred_class);
            % Calculate sensitivity and specificity
            TP = c(1, 1);%true positive
            FN = c(1, 2);%false negative
            TN = c(2, 2);%true negative
            FP = c(2, 1);%false positive
            
            sensitivity = TP / (TP + FN);
            specificity = TN / (TN + FP);
            % Add new rows to the table
            new_row = table(sensitivity, specificity, 'VariableNames', {'Sensitivity', 'Specificity'});
            quality_indexes{k,i} = [quality_indexes{k,i}; new_row];
            
        end
    end
    rif = rif + 1;
end
% Convert the results matrix to a table and display it
T = array2table(results, 'RowNames', rowNames, 'VariableNames', colNames);
disp(T);
% Covert each cell into a matrix 
quality_indexes_cell = cellfun(@table2array, quality_indexes, 'UniformOutput', false);
cell_array1= quality_indexes_cell(1,:);
cell_array2= quality_indexes_cell(2,:);
cell_array3= quality_indexes_cell(3,:);
cell_array4= quality_indexes_cell(4,:);
cell_array5= quality_indexes_cell(5,:);
% Sum the quality indexes across all experiments
sum_quality_indexes = cellfun(@(a, b, c, d, e) a + b + c + d + e, cell_array1, cell_array2, cell_array3, cell_array4, cell_array5, 'UniformOutput', false);
%Compute the mean sensitivity and specificity for the number of experiments
mean_cell_array = cellfun(@(x) x / num_of_experiment, sum_quality_indexes, 'UniformOutput', false);

% Initialize the cell array for standard deviations
std_cell_array = cell(size(cell_array1));
% Loop over each cell to compute the standard deviation
for i = 1:num_classes
for j=1:size(k_values,2)
% I extract the values of sensitivity and specificity for each experiment
values1 = [cell_array1{i}(j,1), cell_array2{i}(j,1), cell_array3{i}(j,1), cell_array4{i}(j,1), cell_array5{i}(j,1)];
values2 = [cell_array1{i}(j,2), cell_array2{i}(j,2), cell_array3{i}(j,2), cell_array4{i}(j,2), cell_array5{i}(j,2)];
% Then compute the standard deviation and store it in the cell array
std_cell_array{i}(j,1) = [std(values1)];
std_cell_array{i}(j,2) = [std(values2)];
end
end
% Convert the mean and standard deviation cell arrays to tables and display them
std_table_array = cell(1,num_classes);
mean_table_array = cell(1,num_classes);
for i = 1:num_classes
mean_table_array{1, i} = array2table(mean_cell_array{1, i}, 'RowNames', colNames, 'VariableNames', {'Sensitivity', 'Specificity'});
fprintf("Mean of 5 observation for class %d and not %d\n", i,i);
disp(mean_table_array{1, i});
end
for i = 1:num_classes              
std_table_array{1, i} = array2table(std_cell_array{1, i}, 'RowNames', colNames, 'VariableNames', {'Sensitivity', 'Specificity'});
fprintf("Std between 5 observation for class %d and not %d\n", i,i);
disp(std_table_array{1, i});
end

