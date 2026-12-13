library(data.table)
setDTthreads(2)

build_score_history <- function(d) {
  teams <- sort(unique(c(d$home_team,d$away_team)))
  n <- length(teams)
  h <- match(d$home_team,teams); a <- match(d$away_team,teams)
  home <- 1-d$neutral_site
  actual <- d$actual_home_margin
  league_prior <- numeric(n)
  out <- matrix(NA_real_,nrow(d),9,dimnames=list(NULL,c(
    "srs2","current_margin","recent_adj_margin","rest_diff","combined_scoring",
    "scoreO","scoreD","elo_mov","early")))
  elo <- numeric(n)
  off_prior <- def_prior <- numeric(n)
  sums <- function(x,g) {
    v <- rowsum(x,g,reorder=FALSE)
    z <- numeric(n)
    z[as.integer(rownames(v))] <- v[,1]
    z
  }
  for (yr in sort(unique(d$season))) {
    games <- which(d$season==yr)
    talent <- rep(NA_real_,n)
    talent[h[games]] <- d$home_talent[games]; talent[a[games]] <- d$away_talent[games]
    talent <- 8*(talent-mean(talent,na.rm=TRUE))/sd(talent,na.rm=TRUE)
    talent[!is.finite(talent)] <- 0
    anchor <- (.6*.4)*league_prior+.4*(talent-1)
    anchor <- anchor-mean(anchor)
    elo <- .56*elo+.44*talent
    off_prior <- .64*off_prior; def_prior <- .64*def_prior
    completed <- games[is.finite(actual[games])]
    score_hist <- data.table(o=c(h[completed],a[completed]),v=c(a[completed],h[completed]),
      day=c(d$day[completed],d$day[completed]),
      points=c(d$homepoints[completed],d$awaypoints[completed])-1.25*c(home[completed],-home[completed]))
    margins <- pmax(-35,pmin(35,actual[games]-2.5*home[games]))
    history <- vector("list",n)
    incidence <- matrix(0,length(games),n)
    incidence[cbind(seq_along(games),h[games])] <- 1
    incidence[cbind(seq_along(games),a[games])] <- -1
    update_srs <- function(index,day,reg) {
      xx <- incidence[index,,drop=FALSE]
      w <- 2^(-as.numeric(day-d$day[games[index]])/55)
      drop(solve(crossprod(xx,xx*w)+diag(reg,n),crossprod(xx,w*margins[index])+reg*anchor))
    }
    update_scores <- function(past,day) {
      off <- off_prior; def <- def_prior; bias <- 0
      if (nrow(past)) {
        w <- 2^(-as.numeric(day-past$day)/1000)
        mo <- sums(w,past$o)+3; md <- sums(w,past$v)+3
        y <- pmin(past$points,60)-29
        for (j in 1:10) {
          off <- (sums(w*(y-def[past$v]-bias),past$o)+3*off_prior)/mo
          def <- (sums(w*(y-off[past$o]-bias),past$v)+3*def_prior)/md
          bias <- sum(w*(y-off[past$o]-def[past$v]))/(sum(w)+1)
        }
      }
      list(off=off,def=def)
    }
    for (block in split(games,d$day[games])) {
      day <- d$day[block[1]]
      ix <- which(d$day[games]<day & is.finite(actual[games]))
      sr <- if(length(ix)) update_srs(ix,day,4) else anchor
      sc <- update_scores(score_hist[day<d$day[block[1]]],day)
      out[block,"srs2"] <- sr[h[block]]-sr[a[block]]
      out[block,"scoreO"] <- sc$off[h[block]]-sc$off[a[block]]
      out[block,"scoreD"] <- sc$def[a[block]]-sc$def[h[block]]
      gap <- elo[h[block]]-elo[a[block]]
      out[block,"elo_mov"] <- gap
      for (i in block) {
        summarize <- function(team) {
          p <- history[[team]]
          if(!length(p)) return(rep(NA_real_,5))
          side <- ifelse(h[p]==team,1,-1)
          opp <- ifelse(side==1,a[p],h[p])
          net <- side*(actual[p]-2.5*home[p])
          pf <- ifelse(side==1,d$homepoints[p],d$awaypoints[p])+sr[opp]/2-1.25*side*home[p]
          pa <- ifelse(side==1,d$awaypoints[p],d$homepoints[p])-sr[opp]/2+1.25*side*home[p]
          c(mean(net),mean(tail(net+sr[opp],5)),min(28,as.numeric(day-max(d$day[p]))),mean(pf),mean(pa))
        }
        hv <- summarize(h[i]); av <- summarize(a[i])
        out[i,c("current_margin","recent_adj_margin","rest_diff","combined_scoring")] <- c(hv[1:3]-av[1:3],sum(hv[4:5]+av[4:5]))
      }
      for (i in block[is.finite(actual[block])]) {
        history[[h[i]]] <- c(history[[h[i]]],i)
        history[[a[i]]] <- c(history[[a[i]]],i)
      }
      residual <- actual[block]-gap-2.5*home[block]
      step <- ifelse(is.finite(residual),.12*pmax(-32,pmin(residual,32)),0)
      elo <- elo+sums(step,h[block])-sums(step,a[block])
    }
    if(length(completed)) league_prior <- update_srs(match(completed,games),max(d$day[completed]),2)
    sc <- update_scores(score_hist,if(length(completed)) max(d$day[completed]) else max(d$day[games]))
    off_prior <- sc$off; def_prior <- sc$def
    out[games,"early"] <- as.integer(d$season_type[games]=="regular" & d$week[games]<=4)
  }
  cbind(d,as.data.table(out))
}

build_drive_ratings <- function(d,drive) {
  teams <- sort(unique(c(d$home_team,d$away_team)))
  h <- match(d$home_team,teams); a <- match(d$away_team,teams)
  ids <- seq_len(nrow(d)); n <- length(teams)
  fields <- c("n","adjusted_ppd","ppd_close","start","yards_per_play","turnover_rate")
  key <- paste(drive$game_id,drive$team)
  sides <- function(t) drive[match(paste(d$game_id,t),key),..fields]
  r <- rbind(data.table(o=h,v=a,site=1-d$neutral_site,season=d$season,day=d$day,g=ids,sides(d$home_team)),
             data.table(o=a,v=h,site=d$neutral_site-1,season=d$season,day=d$day,g=ids,sides(d$away_team)))
  metrics <- c("adjusted_ppd","ppd_close","yards_per_play","turnover_rate")
  tally <- function(x,group) {
    a <- rowsum(x,group,reorder=FALSE)
    z <- matrix(0,n,ncol(a))
    z[as.integer(rownames(a)),] <- a
    z
  }
  old_o <- old_d <- matrix(0,n,4)
  outnames <- c("drive_rating_off_yards_per_play","drive_rating_def_yards_per_play",
    "drive_rating_gap_adjusted_ppd","drive_rating_off_turnover_rate",
    "drive_drive_pace","drive_last5_diff_start")
  out <- matrix(NA_real_,nrow(d),length(outnames),dimnames=list(NULL,outnames))
  adjust <- function(rows,w,prior_o,prior_d) {
    if(!nrow(rows)) return(list(o=prior_o,d=prior_d))
    x <- as.matrix(rows[,..metrics])
    weights <- is.finite(x)*w
    y <- sweep(x,2,c(2.1,2.1,5.5,.105))
    y[,1:2] <- y[,1:2]-.095*rows$site
    y[!is.finite(y)] <- 0
    O <- prior_o; D <- prior_d; bias <- rep(0,ncol(y))
    no <- tally(weights,rows$o)+3; nd <- tally(weights,rows$v)+3
    for(i in 1:9) {
      shifted <- sweep(y,2,bias)
      O <- (tally(weights*(shifted-D[rows$v,]),rows$o)+3*prior_o)/no
      D <- (tally(weights*(shifted-O[rows$o,]),rows$v)+3*prior_d)/nd
      bias <- colSums(weights*(y-O[rows$o,]-D[rows$v,]))/(colSums(weights)+.1)
    }
    list(o=O,d=D)
  }
  for(yr in sort(unique(d$season))) {
    g <- which(d$season==yr)
    plays <- r[season==yr & !is.na(n)][order(day,g)]
    for(block in split(g,d$day[g])) {
      cutoff <- d$day[block[1]]
      past <- plays[day<cutoff]
      fit <- adjust(past,2^(-as.numeric(cutoff-past$day)/60),old_o*.64,old_d*.64)
      od <- fit$o[h[block],,drop=FALSE]-fit$o[a[block],,drop=FALSE]
      dd <- fit$d[a[block],,drop=FALSE]-fit$d[h[block],,drop=FALSE]
      last5 <- matrix(NA_real_,n,2)
      if(nrow(past)) {
        recent <- past[,tail(.I,5L),by=o]$V1
        sample <- past[recent]
        avg <- as.matrix(sample[,.(n,start)])
        good <- is.finite(avg); avg[!good] <- 0
        counts <- tally(good*1,sample$o)
        last5 <- tally(avg,sample$o)/pmax(1,counts)
        last5[counts==0] <- NA
      }
      pace <- rowMeans(cbind(last5[h[block],1],last5[a[block],1]),na.rm=TRUE)
      pace[!is.finite(pace)] <- 11.5
      out[block,] <- cbind(od[,3],dd[,3],od[,1]+dd[,1],od[,4],pace,last5[h[block],2]-last5[a[block],2])
    }
    fit <- adjust(plays,2^(-as.numeric(max(d$day[g])-plays$day)/100),old_o*.4,old_d*.4)
    old_o <- fit$o; old_d <- fit$d
  }
  cbind(d,as.data.table(out))
}

build_context <- function(d) {
  d[,delta_talent:=home_talent-away_talent]
  hc <- d$home_conference; ac <- d$away_conference
  for (league in c("ACC","American Athletic","Big 12","Big Ten","Conference USA","FBS Independents",
                   "Mid-American","Mountain West","Pac-12","SEC","Sun Belt")) {
    set(d,j=paste0("conf_",league),value=as.integer(hc==league)-as.integer(ac==league))
  }
  same <- hc==ac
  same[is.na(same)] <- FALSE
  power <- function(conf,y) conf %in% c("ACC","Big Ten","SEC","Big 12") | (conf=="Pac-12" & y<=2023)
  d[,power_diff:=as.integer(power(hc,season))-as.integer(power(ac,season))]
  d[,conference_game:=as.integer(same)]
  d[,venue_year:=(1-neutral_site)*(season-2020)/5]
  for (nm in c("delta_talent","elo_mov","recent_adj_margin","combined_scoring","drive_rating_gap_adjusted_ppd")) {
    set(d,j=paste0("interop_",nm),value=d[[nm]]*!same)
    set(d,j=paste0("postseason_",nm),value=d[[nm]]*(d$season_type!="regular"))
  }
  d
}

smooth_efficiency <- function(d,inputs) {
  for (name in inputs[startsWith(inputs,"smooth3_delta_last5_")]) {
    metric <- sub("^smooth3_delta_last5_","",name)
    get_side <- function(side) {
      cur <- d[[paste(side,"last5",metric,sep="_")]]
      prior <- d[[paste(side,"prior",metric,sep="_")]]
      n <- d[[paste0(side,"_last5_",metric,"_n")]]
      w <- pmin(1,pmax(0,n)/3)
      w[!is.finite(w)] <- 1
      take <- is.finite(cur)&is.finite(prior)
      cur[take] <- w[take]*cur[take]+(1-w[take])*prior[take]
      cur[!is.finite(cur)] <- prior[!is.finite(cur)]
      cur
    }
    set(d,j=name,value=get_side("home")-get_side("away"))
  }
  for (name in inputs[startsWith(inputs,"delta_prior_")]) {
    field <- sub("^delta_","",name)
    set(d,j=name,value=d[[paste0("home_",field)]]-d[[paste0("away_",field)]])
  }
  for (name in inputs[startsWith(inputs,"smooth3_both_")]) {
    cur <- d[[sub("^smooth3_","",name)]]
    prior <- d[[sub("^smooth3_both_(last5|decay)_","both_prior_",name)]]
    cur[!is.finite(cur)] <- prior[!is.finite(cur)]
    w <- pmin(1,pmax(0,pmin(d$home_last5_games,d$away_last5_games))/3)
    take <- is.finite(cur)&is.finite(prior)&is.finite(w)
    cur[take] <- w[take]*cur[take]+(1-w[take])*prior[take]
    set(d,j=name,value=cur)
  }
  d
}
