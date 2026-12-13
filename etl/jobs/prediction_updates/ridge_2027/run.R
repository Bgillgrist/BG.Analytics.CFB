args <- commandArgs(TRUE)
if(!length(args) %in% 4:5) stop("Expected target season, cutoff date, output path, cache path, and optional history mode.")
year <- as.integer(args[1])
cutoff <- as.Date(args[2])
history <- length(args)==5L && args[5]=="history"
if(is.na(year)||year<2021L||is.na(cutoff)) stop("Invalid ridge season or cutoff.")

source("sources.R")
source("build_features.R")
source("opponent_adjustment.R")
source("model.R")
d <- pull_neon(year,as_of=as.IDate(cutoff),allow_tbd_history=history)
if(!any(d$season==year)) stop("No FBS rows for the requested season.")
read_cfbd <- new_cfbd_reader(args[4],active_season=min(year,as.integer(format(cutoff,"%Y"))))
coach <- pull_coach_changes(d,read_cfbd,max_year=as.integer(format(cutoff,"%Y")))
drive <- pull_drive_summaries(d,read_cfbd)
if(!nrow(drive)) stop("No CFBD drives were available for ridge history.")
adjusted <- build_opponent_adjustment(d,drive)
d <- build_context(build_drive_ratings(build_score_history(d),drive))
stopifnot(identical(d$game_id,adjusted$game_id),identical(d$game_id,coach$game_id))
d <- cbind(d,adjusted[,-1],coach[,-1])

vars <- fread("feature_list.csv",sep=",")$covariate
stopifnot(length(vars)==60L,!anyDuplicated(vars))
d <- smooth_efficiency(d,vars)
years <- sort(unique(d$season))
first <- if(history || year<2024L) 2018L else 2021L
raw <- rbindlist(lapply(years[years>=first],function(yr) fit_season(d,vars,yr)$predictions))
make_calibrated <- function(first_raw,first_calibrated) {
  subset <- raw[season>=first_raw]
  rbindlist(lapply(years[years>=first_calibrated],function(yr)
    calibrate_season(subset,yr)$predictions))
}
modern <- if(year>=2023L) make_calibrated(2021L,2023L) else NULL
early <- if(first==2018L) make_calibrated(2018L,2019L) else NULL
output_years <- if(history) years[years>=2021L] else year
final <- rbindlist(lapply(output_years,function(yr) {
  calibrated <- if(yr>=2024L) modern else early
  slope <- fit_win_probability(calibrated,yr)
  calibrated[season==yr,.(game_id,predicted_home_margin,homewinprob=plogis(slope*predicted_home_margin))]
}))
stopifnot(!anyDuplicated(final$game_id),all(is.finite(final$predicted_home_margin)),all(is.finite(final$homewinprob)))
fwrite(final,args[3])
