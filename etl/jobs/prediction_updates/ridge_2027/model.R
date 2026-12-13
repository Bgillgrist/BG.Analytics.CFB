ridge_fit <- function(x,y,w,penalty) {
  drop(solve(crossprod(x,x*w)+diag(penalty),crossprod(x,y*w)))
}

normalize_features <- function(train,test,vars) {
  x <- as.matrix(train[,..vars]); z <- as.matrix(test[,..vars])
  x[!is.finite(x)] <- NA_real_
  med <- vapply(seq_along(vars),function(k) {
    v <- x[,k]
    if(all(is.na(v))) stop("Feature unavailable throughout training: ",vars[k])
    median(v,na.rm=TRUE)
  },numeric(1))
  for(k in seq_along(vars)) {
    x[is.na(x[,k]),k] <- med[k]
    z[!is.finite(z[,k]),k] <- med[k]
  }
  center <- colMeans(x)
  scale <- sqrt(colMeans(sweep(x,2,center)^2))
  scale[scale<1e-10] <- 1
  list(x=cbind(1,sweep(sweep(x,2,center),2,scale,"/")),
       z=cbind(1,sweep(sweep(z,2,center),2,scale,"/")),
       med=med,center=center,scale=scale)
}

fit_season <- function(d,vars,year) {
  train <- d[season>=2015 & season<year & is.finite(actual_home_margin)]
  test <- d[season==year]
  stopifnot(nrow(train)>60,nrow(test)>0)
  s <- normalize_features(train,test,vars)
  weight <- 2^(-(year-1-train$season)/5)
  beta <- ridge_fit(s$x,train$actual_home_margin,weight,c(0,rep(450,length(vars))))
  list(predictions=test[,.(game_id,season,week,home_team,away_team,neutral_site,actual_home_margin)
                         ][,raw_margin:=drop(s$z%*%beta)],
       coefficients=data.table(covariate=c("intercept",vars),coefficient=beta,median=c(NA,s$med),
                               center=c(NA,s$center),scale=c(NA,s$scale)))
}

calibrate_season <- function(out_of_sample,year) {
  train <- out_of_sample[season<year & is.finite(raw_margin) & is.finite(actual_home_margin)]
  test <- copy(out_of_sample[season==year])
  stopifnot(nrow(train)>3,nrow(test)>0)
  design <- function(v) cbind(1,1-v$neutral_site,v$raw_margin)
  weights <- 2^(-(year-1-train$season)/2)
  beta <- ridge_fit(design(train),train$actual_home_margin-train$raw_margin,weights,c(300,350,100000))
  test[,predicted_home_margin:=raw_margin+drop(design(test)%*%beta)]
  test[,home_spread:=-predicted_home_margin]
  list(predictions=test,coefficients=data.table(term=c("intercept","non_neutral_site","raw_ridge_prediction"),coefficient=beta))
}


# A single monotone, symmetric conversion fitted to prior out-of-sample forecasts.
fit_win_probability <- function(predictions,target_season) {
  train <- predictions[season<target_season & is.finite(predicted_home_margin) &
                       is.finite(actual_home_margin) & actual_home_margin!=0]
  stopifnot(nrow(train)>100,length(unique(train$actual_home_margin>0))==2L)
  b <- unname(coef(glm(I(actual_home_margin>0) ~ 0+predicted_home_margin,
    data=train,weights=2^(-(target_season-1-train$season)/2),family=quasibinomial())))
  if(length(b)!=1L || !is.finite(b) || b<=0) stop("Invalid spread-to-win calibration.")
  b
}
