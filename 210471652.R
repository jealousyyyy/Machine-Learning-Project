#dataset from https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data/data
#dataset from https://www.kaggle.com/datasets/arunjangir245/boston-housing-dataset/data?select=BostonHousing.csv


setwd("~/Uni Study/Machine Learning/Coursework")
# #install.packages(c("factoextra","cluster","NbClust","outliers","fpc"))
# #install.packages("cli")
# #install.packages("kknn")
# install.packages("Rtsne")
# install.packages("dbscan")
# install.packages("DALEX")
# install.packages("Metrics")
# install.packages("plotly")
# install.packages("htmltools")
library(ggplot2)
library(dplyr)
library(factoextra)
library(cluster)
library(NbClust)
library(outliers)
library(fpc)
library(gridExtra)
library(caret)
library(e1071)
library(pROC)
library(tidyverse)
library(glmnet)
library(kknn)
library(rpart)
library(randomForest)
library(Rtsne)
library(dbscan)
library(xgboost)
library(DALEX)
library(Metrics)

BostonHousing <- read.csv("BostonHousing.csv", stringsAsFactors = T)
BreastCancerData <- read.csv("BreastCancerData.csv")

#Using Breast Cancer data set for Unsupervised Learning
#Unsupervised Learning Techniques

#Question 1: Are there distinct subgroups of tumors based on their characteristics?
#use k means clustering
breastcancerdata_numeric <- BreastCancerData %>% select(c(-id, -diagnosis, -X)) 

set.seed(42)
fviz_nbclust(breastcancerdata_numeric, kmeans, method = "wss")
k <- 3 
kmeans_results <- kmeans(breastcancerdata_numeric, centers = k)
BreastCancerData$cluster <- as.factor(kmeans_results$cluster)

ggplot(BreastCancerData, aes(x = radius_mean, y = texture_mean, color=cluster)) + geom_point() + theme_minimal()


#Question 2: Can we identify outliers or anomalies within the data set that may represent unusual tumor characteristics?
outlier_data <- boxplot.stats(BreastCancerData$radius_mean)$out
ggplot(BreastCancerData, aes(x = factor(1), y = radius_mean)) + geom_boxplot() + geom_jitter(width = 0.1) + theme_minimal()

#Question 3: Can the algorithm identify patterns that are indicative of tumor severity? 
#using hierarachical clustering

dist_maxtrix <- dist(breastcancerdata_numeric, method = "euclidean")
hc <- hclust(dist_maxtrix, method = "ward.D2")
#install.packages("dynamicTreeCut")
#install.packages("dendextend")

library(dynamicTreeCut)
library(dendextend)
dist_maxtrix <- as.matrix(dist_maxtrix)
clusters <- cutreeDynamic(dendro = hc, distM = dist_maxtrix, method = "hybrid")
plot(hc, labels = FALSE)
rect.hclust(hc, h = 15000)

par(mar =c(5,4,1,2))
plot(hc, cex = 0.6)
dendro <- as.dendrogram(hc)
dendro_colored <- color_branches(dendro, k = 5)
plot(dendro_colored) #identifying it with different colours

#PCA insights
pca_results <- prcomp(breastcancerdata_numeric, scale = TRUE)
BreastCancerData$Diagnosis <- factor(BreastCancerData$diagnosis, levels = c("B", "M"))
fviz_pca_ind(pca_results, 
             col.ind = BreastCancerData$diagnosis, # Color by Diagnosis
             palette = c("#00AFBB", "#FC4E07"),
             addEllipses = TRUE) 

# Scree plot to show variance
fviz_eig(pca_results)

# Biplot
fviz_pca_biplot(pca_results, repel = TRUE) # repel will avoid text overlapping

# Using plotly to make the results as an interactive plot
library(plotly)
library(htmltools)
pca_data <- as.data.frame(pca_results$x)
pca_data$diagnosis <- BreastCancerData$diagnosis

plot_ly(pca_data, x = ~PC1, y = ~PC2, color = ~diagnosis, text = ~row.names(pca_data), mode = "markers")

#Question 4: How does the variability in breast cancer tumor characteristics manifest in spatial clusters, 
#and what does this tell us about the dataset density distribution?

#using DBSCAN
breastcancer_clustering <- BreastCancerData[, -c(1,2)]
breastcancer_clustering <- BreastCancerData %>% 
  select(-id, -diagnosis, -X) %>%
  select_if(is.numeric)


breastcancer_clustering <- scale(breastcancer_clustering)
set.seed(123)
dbscan_result <- dbscan(breastcancer_clustering, eps = 0.5, MinPts = 10)
plot(dbscan_result, breastcancer_clustering)
fviz_cluster(list(data = breastcancer_clustering, cluster= dbscan_result$cluster))

#Question 5: How can we visually explore the similarity between breast cancer tumors in a low-dimensional space 
#to uncover patterns or groupings not immediately apparent in high-dimensional data?

#using t-SNE
set.seed(42)
tsne_result <- Rtsne(breastcancer_clustering, dims = 2, perplexity = 30, verbose = TRUE)

tsne_data <- data.frame(Dimension_1 = tsne_result$Y[,1], Dimension_2 = tsne_result$Y[,2])
tsne_data$cluster <- as.factor(dbscan_result$cluster)

#Predicting 
ggplot(tsne_data, aes(x = Dimension_1, y = Dimension_2, color = cluster)) + geom_point(alpha = 0.7) + theme_minimal() +
  labs(title = "t-SNE of Breast Cancer Data", x = "Dimension 1", y = "Dimension 2")





#Using Breast Cancer data set for Classification

#Classification Techniques
#Question: Can we accurately classify breast cancer tumors as benign or malignant based on various computed features of a breast mass?
#checking variables 

# logistic regression
breastcancer_lr <- BreastCancerData
breastcancer_lr$Diagnosis <- factor(breastcancer_lr$diagnosis, levels = c("B", "M"))
breastcancer_lr <- breastcancer_lr %>% select(-X, -id)
 
#checking variables:
# Convert Diagnosis to numeric
breastcancer_lr$Diagnosis_num <- ifelse(breastcancer_lr$Diagnosis == 'M', 1, 0)

# Calculate correlation of all numeric predictors with the outcome
cor_data <- cor(breastcancer_lr[, sapply(breastcancer_lr, is.numeric)])
cor_diagnosis <- cor_data['Diagnosis_num',]
high_cor_features <- names(which(abs(cor_diagnosis) > 0.5)) # Select highly correlated features
print(high_cor_features)
#removing details after identifying variables
breastcancer_lr <- breastcancer_lr %>% select(-Diagnosis_num)

set.seed(123)
trainingSamples_lr <- createDataPartition(breastcancer_lr$Diagnosis, p = 0.8, list = FALSE)
trainData_lr <- breastcancer_lr[trainingSamples_lr, ]
testData_lr <- breastcancer_lr[-trainingSamples_lr, ]

model_lr <- glm(Diagnosis ~ radius_mean + perimeter_mean + area_mean + compactness_mean + concavity_mean + concave.points_mean + radius_se + perimeter_worst + area_worst + compactness_worst + concavity_worst + concave.points_worst, data = trainData_lr, family = binomial)
summary(model_lr)


#Prediction part
pred <- predict(model_lr, testData_lr, type = "response")
predClass_lr <- ifelse(pred > 0.5, "M", "B")
predClass_lr <- factor(predClass_lr, levels = levels(testData_lr$Diagnosis)) 

confusionMatrix(predClass_lr, testData_lr$Diagnosis)

#using cross-validation
train_control_lr <- trainControl(method = "cv", number = 10, classProbs = TRUE)
Model_lr_cv <- train(Diagnosis ~ ., data = breastcancer_lr, method = "glm",
                     family = "binomial", trControl = train_control_lr)
print(Model_lr_cv)

# Convert predictions and actual labels to numeric binary format for AUC calculation
actual_binary_lr <- ifelse(testData_lr$Diagnosis == "M", 1, 0)
predicted_probabilities_lr <- predict(model_lr, testData_lr, type = "response")
roc_curve_lr <- pROC::roc(actual_binary_lr, predicted_probabilities_lr)
auc_value_lr <- pROC::auc(roc_curve_lr)
auc_value_lr

# decision trees
library(rpart.plot)
breastcancer_dt <- BreastCancerData
breastcancer_dt$Diagnosis <- factor(BreastCancerData$diagnosis, levels = c("B", "M"))
breastcancer_dt <- breastcancer_dt %>% select(-X, -id)

set.seed(123)
trainIndex_dt <- createDataPartition(breastcancer_dt$Diagnosis, p = 0.8, list = FALSE)
trainData_dt <- breastcancer_dt[trainIndex_dt, ]
testData_dt <- breastcancer_dt[-trainIndex_dt, ]

#plotting tree
model_dt <- rpart(Diagnosis ~ radius_mean + perimeter_mean + area_mean + compactness_mean + concavity_mean + concave.points_mean + radius_se + perimeter_worst + area_worst + compactness_worst + concavity_worst + concave.points_worst, data = trainData_dt, method = "class")
rpart.plot(model_dt)

#prediction part
pred_dt <- predict(model_dt, testData_dt, type = "class")
pred_dt <- factor(pred_dt, levels = levels(testData_dt$Diagnosis))
confusionMatrix(pred_dt, testData_dt$Diagnosis)

# Convert predictions and actual labels to numeric binary format for AUC calculation
actual_binary_dt <- ifelse(testData_dt$Diagnosis == "M", 1, 0)
predicted_probabilities_dt <- predict(model_dt, testData_dt, type = "prob")[,2]
roc_curve_dt <- pROC::roc(actual_binary_dt, predicted_probabilities_dt)
auc_value_dt <- pROC::auc(roc_curve_dt)
auc_value_dt


# random forest

library(mice)
breastcancer_rf <- BreastCancerData
breastcancer_rf$Diagnosis <- factor(breastcancer_rf$diagnosis, levels = c("B", "M"))
breastcancer_rf <- breastcancer_rf %>% select(-X, -id)

set.seed(123)
trainIndex_rf <- createDataPartition(breastcancer_rf$Diagnosis, p = 0.8, list = FALSE)
trainData_rf <- breastcancer_rf[trainIndex_rf, ]
testData_rf <- breastcancer_rf[-trainIndex_rf, ]

model_rf <- randomForest(Diagnosis ~ radius_mean + perimeter_mean + area_mean + compactness_mean + concavity_mean + concave.points_mean + radius_se + perimeter_worst + area_worst + compactness_worst + concavity_worst + concave.points_worst, data = trainData_rf)
print(model_rf)

#importance of variables
importance(model_rf)
varImpPlot(model_rf)

#Prediction part
predicted_classes_rf <- predict(model_rf, testData_rf, type = "class")
confusionMatrix(predicted_classes_rf, testData_rf$Diagnosis)

# ROC and AUC analysis
actual_binary_rf <- ifelse(testData_rf$Diagnosis == "M", 1, 0)
predicted_probabilities_rf <- predict(model_rf, testData_rf, type = "prob")[, 2]
roc_curve_rf <- pROC::roc(actual_binary_rf, predicted_probabilities_rf)
auc_value_rf <- pROC::auc(roc_curve_rf)
print(auc_value_rf)



# SVM
breastcancer_svm <- BreastCancerData
breastcancer_svm$Diagnosis <- factor(breastcancer_svm$diagnosis, levels = c("B", "M"))
breastcancer_svm <- breastcancer_svm %>% select(-X, -id)

set.seed(123)
trainingRows_svm <- sample(1:nrow(breastcancer_svm), 0.8 * nrow(breastcancer_svm))
trainData_svm <- breastcancer_svm[trainingRows_svm, ]
testData_svm <- breastcancer_svm[-trainingRows_svm, ]

model_svm <- svm(Diagnosis ~ radius_mean + perimeter_mean + area_mean + compactness_mean + concavity_mean + concave.points_mean + radius_se + perimeter_worst + area_worst + compactness_worst + concavity_worst + concave.points_worst, data = trainData_svm, kernel = 'linear')
summary(model_svm)

#Prediction
predictions_svm <- predict(model_svm, testData_svm)
table(predictions_svm, testData_svm$Diagnosis)

predictions_numeric <- as.numeric(predictions_svm) - 1  # Converts factor levels to 0 and 1
actual_numeric <- as.numeric(testData_svm$Diagnosis) - 1  # Ensure actual outcomes are in the same numeric format
model_svm_prob <- svm(Diagnosis ~ radius_mean + perimeter_mean + area_mean + compactness_mean + concavity_mean + concave.points_mean + radius_se + perimeter_worst + area_worst + compactness_worst + concavity_worst + concave.points_worst, data = trainData_svm, kernel = 'linear', probability = TRUE)
prob_predictions_svm <- attr(predict(model_svm_prob, testData_svm, probability = TRUE), "probabilities")[,2]  # Assuming second column is the class of interest, usually "M"

roc_curve_svm <- pROC::roc(response = actual_numeric, predictor = prob_predictions_svm)
auc_value_svm <- pROC::auc(roc_curve_svm)
print(auc_value_svm)

plot(roc_curve_svm, main = "ROC Curve for SVM Model", col = "#1c61b6", lwd = 2)
abline(a = 0, b = 1, lty = 2, col = "red")



# xg boost

breastcancer_xgb <- BreastCancerData
breastcancer_xgb$Diagnosis <- ifelse(breastcancer_xgb$diagnosis == "M", 1, 0)
breastcancer_xgb <- breastcancer_xgb %>% select(-X, -id)

data_mat <- model.matrix(~ radius_mean + perimeter_mean + area_mean + compactness_mean + concavity_mean + concave.points_mean + radius_se + perimeter_worst + area_worst + compactness_worst + concavity_worst + concave.points_worst - 1, data = breastcancer_xgb) # Removing the intercept, ensure `Diagnosis` is not included
label <- breastcancer_xgb$Diagnosis

set.seed(123)

train_rowsXG <- sample(1:nrow(data_mat), 0.8 * nrow(data_mat))
train_dataXG <- xgb.DMatrix(data = data_mat[train_rowsXG, ], label = label[train_rowsXG])
test_dataXG <- xgb.DMatrix(data = data_mat[-train_rowsXG, ], label = label[-train_rowsXG])

# Adjust the parameters for binary classification
params <- list(
  booster = "gbtree",
  objective = "binary:logistic",
  eta = 0.3,
  max_depth = 6,
  subsample = 0.7,
  colsample_bytree = 0.7
)

# Train the model
xgb_model <- xgb.train(
  params = params,
  data = train_dataXG,
  nrounds = 150,
  watchlist = list(eval = test_dataXG, train = train_dataXG),
  print_every_n = 10,
  early_stopping_rounds = 10,
  maximize = FALSE 
)

# Predicttion part
predictions_xgb <- predict(xgb_model, test_dataXG)
# Convert probabilities to binary classes based on a 0.5 threshold or use pROC to find optimal threshold
predicted_classes <- ifelse(predictions_xgb > 0.5, 1, 0)

roc_curve_xgb <- pROC::roc(label[-train_rowsXG], predictions_xgb)
auc_value_xgb <- pROC::auc(roc_curve_xgb)
print(paste("AUC on test set:", auc_value_xgb))

# Plot feature importance
importance_matrix <- xgb.importance(feature_names = colnames(data_mat), model = xgb_model)
xgb.plot.importance(importance_matrix)



#Using Boston housing data set for Regression
#Regression Techniques
#Question: How do various neighborhood characteristics influence the median value of owner-occupied homes in Boston? 
summary(BostonHousing) #checking for nas
BostonHousing$rm[is.na(BostonHousing$rm)] <- median(BostonHousing$rm, na.rm = TRUE)
summary(BostonHousing)

#Linear Regression

#understanding variables to use:
library(MASS)
stepwise_model <- stepAIC(lm(medv ~ ., data = BostonHousing), direction = "both")
summary(stepwise_model)
#use zn + nox + rm +dis + rad + tax + ptratio + b + lstat

bostonhousing_linreg <- BostonHousing
lm_model_linreg <- lm(medv ~ zn + nox + rm +dis + rad + tax + ptratio + b + lstat, data = bostonhousing_linreg)
summary(lm_model_linreg)

#updated model
lm_model_linreg <- lm(medv ~ nox + rm +dis + rad + tax +ptratio + b + lstat, data = bostonhousing_linreg)

#prediction part
bostonhousing_linreg$predicted <- predict(lm_model_linreg, bostonhousing_linreg)
ggplot(bostonhousing_linreg, aes(x = medv, y = predicted)) + geom_point() + geom_line(color = "blue", linetype = "dashed") + 
  labs(title = "Linear Regression Predictions", x = "Actual Values", y = "Predicted Values" )

# Model effectiveness
lm_predictions <- predict(lm_model_linreg, bostonhousing_linreg)
lm_resid <- bostonhousing_linreg$medv - lm_predictions
lm_rmse <- sqrt(mean(lm_resid^2))
lm_mae <- mean(abs(lm_resid))

cat("Linear Regression RMSE:", lm_rmse, "\n")
cat("Linear Regression MAE:", lm_mae, "\n")

bostonhousing_linreg$residuals <- lm_resid
ggplot(bostonhousing_linreg, aes(x = predicted, y = residuals)) + geom_point() + geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  labs(title = "Residuals for Linear Regression Model", x = "Predicted Values", y = "Residuals")


#ridge regression
library(ggplot2)
library(glmnet)
bostonhousing_rdg <- BostonHousing
summary(bostonhousing_rdg)

X <- as.matrix(bostonhousing_rdg[, c("zn", "nox", "rm", "dis", "rad", "tax", "ptratio", "b", "lstat")])
y <- bostonhousing_rdg$medv

bostonhousing_ridge <- cv.glmnet(X, y, alpha = 0)
plot(bostonhousing_ridge)

ridge_best_lambda <- bostonhousing_ridge$lambda.min

#Prediction
ridge_pred <- predict(bostonhousing_ridge, s = ridge_best_lambda, newx = X)

#residuals
ridge_resid <- y - ridge_pred
bostonhousing_rdg$ridge_residuals <- ridge_resid

ridge_rmse <- sqrt(min(bostonhousing_ridge$cvm))
cat("Best Lambda for Ridge:", ridge_best_lambda, "\n")
cat("Ridge Regression RMSE at Best Lambda:", ridge_rmse, "\n")

plot_data <- data.frame(
  Predicted = as.vector(ridge_pred),
  Residuals = as.vector(ridge_resid)
)

# Plot residuals for Ridge
ggplot(plot_data, aes(x = Predicted, y = Residuals)) +
  geom_point() +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  labs(title = "Residuals for Ridge Regression Model", x = "Predicted Values", y = "Residuals")




#Knn regression
library(kknn)

bostonhousing_knn <- BostonHousing
summary(bostonhousing_knn)

set.seed(123)
index_knn <- createDataPartition(bostonhousing_knn$medv, p = 0.8, list = FALSE)
train_data_knn <- bostonhousing_knn[index_knn, ]
test_data_knn <- bostonhousing_knn[-index_knn, ]

knn_fit <- kknn(medv ~ zn + nox + rm + dis + rad + tax + ptratio + b + lstat, 
                train = train_data_knn, 
                test = test_data_knn, 
                k = 5)

# Predictions part
pred_knn <- predict(knn_fit, newdata = test_data_knn)
test_data_knn$predicted <- pred_knn

# Plotting the results
ggplot(test_data_knn, aes(x = medv, y = predicted)) + 
  geom_point() + 
  geom_line(color = "blue", linetype = "dotted") + 
  labs(title = "KNN Regression Predictions", x = "Actual Values", y = "Predicted Values")

# Assessing model effectiveness
knn_resid <- test_data_knn$medv - pred_knn
knn_rmse <- sqrt(mean(knn_resid^2))
knn_mae <- mean(abs(knn_resid))

cat("KNN regression RMSE:", knn_rmse, "\n")
cat("KNN regression MAE:", knn_mae, "\n")

# Plot residuals
test_data_knn$residuals <- knn_resid
ggplot(test_data_knn, aes(x = predicted, y = residuals)) + 
  geom_point() + 
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  labs(title = "Residuals for KNN Regression Model", x = "Predicted Values", y = "Residuals")

#polynomial regression
bostonhousing_pr <- BostonHousing

# Defining the polynomial regression formula with specified variables
# Here we apply polynomial terms to 'rm' and 'lstat' only
pr_formula <- medv ~ poly(rm, 2) + poly(lstat, 2) +
  zn + nox + dis + rad + tax + ptratio + b

set.seed(123)
poly_model_pr <- lm(pr_formula, data = bostonhousing_pr)
summary(poly_model_pr)

#updated formula
#pr_formula <- medv ~ poly(rm, 2) + poly(lstat, 2) + nox + dis + ptratio + b
#summary(poly_model_pr)

# Prediction part - predicting over the original dataset for simplicity
bostonhousing_pr$predicted_poly <- predict(poly_model_pr, newdata = bostonhousing_pr)
bostonhousing_pr$residuals_poly <- bostonhousing_pr$medv - bostonhousing_pr$predicted_poly
pr_rmse <- sqrt(mean(bostonhousing_pr$residuals_poly^2))
cat("Polynomial regression RMSE:", pr_rmse, "\n")

# Since 'rm' and 'lstat' are used as examples for polynomial terms, we will plot against 'rm' for visualization
ggplot(bostonhousing_pr, aes(x = rm, y = medv)) +
  geom_point() +
  geom_smooth(aes(y = predicted_poly), method = "lm", color = "blue", formula = y ~ poly(x, 2)) +
  labs(title = "Polynomial Regression Model", x = "Avg Number of Rooms per Dwelling", y = "Median Value of Homes ($1000's)")

#elastic net regression
bostonhousing_en <- BostonHousing
X <- as.matrix(bostonhousing_en[, c('zn', 'nox', 'rm', 'dis', 'rad', 'tax', 'ptratio', 'b', 'lstat')])
y <- bostonhousing_en$medv
set.seed(123)
cv_elasticnet <- cv.glmnet(X, y, type.measure = "mse", alpha = 0.5) # Alpha set to 0.5 for a balanced Elastic Net
plot(cv_elasticnet)
best_lambda <- cv_elasticnet$lambda.min
cat('Optimal lambda:', best_lambda, "\n")
final_elasticnet_model <- glmnet(X, y, alpha = 0.5, lambda = best_lambda)

# Predictions
predicted_enet <- predict(final_elasticnet_model, newx = X, s = best_lambda)
predicted_enet <- as.vector(predicted_enet) # Convert matrix to vector

# Adding predicted values to the original dataset 
bostonhousing_en$predicted_enet <- predicted_enet

# Plotting
ggplot(bostonhousing_en, aes(x = medv, y = predicted_enet)) +
  geom_point() +
  geom_smooth(method = "lm", color = "red") +
  labs(title = "Elastic Net Regression Predictions", x = "Actual Median Value ($1000's)", y = "Predicted Median Value")










