build_opponent_adjustment <- function(d,drive) {
  stopifnot(!is.unsorted(d$day), !anyDuplicated(d$game_id))
  teams <- sort(unique(c(d$home_team,d$away_team)))
  h <- match(d$home_team,teams); a <- match(d$away_team,teams); n <- length(teams)
  m <- nrow(d)
  metrics <- c('ppa','successrate','explosiveness','passingplays_ppa','rushingplays_ppa','stuffrate')
  fields <- c(paste0('offense_',metrics),paste0('defense_',metrics))
  ledger <- rbind(data.table(g=1:m,team=h,opp=a,hfa=1-d$neutral_site,side='home'),
                  data.table(g=1:m,team=a,opp=h,hfa=d$neutral_site-1,side='away'))
  ledger[, `:=`(year=d$season[g], day=d$day[g])]
  setorder(ledger,year,team,day,g)
  as_pair <- function(field) {
    v <- c(d[[paste0('home_',field)]],d[[paste0('away_',field)]])
    v[ledger$g + m*(ledger$side=='away')]
  }
  ledger[, own_tal := as_pair('talent')]
  paired <- match(ledger$g+m*(ledger$side=='home'),ledger$g+m*(ledger$side=='away'))
  ledger[, own_count := as_pair('last5_games')]
  ledger[, own_net := (2*(side=='home')-1)*d$actual_home_margin[g] - 2.5*hfa]
  raw <- matrix(NA_real_,nrow(ledger),length(fields),dimnames=list(NULL,fields))
  ready <- matrix(NA_real_,nrow(ledger),length(fields))
  groups <- split(seq_len(nrow(ledger)),interaction(ledger$year,ledger$team,drop=TRUE))
  for(j in seq_along(fields)) {
    mu <- as_pair(paste0('last5_',fields[j]))
    cnt <- as_pair(paste0('last5_',fields[j],'_n'))
    for(ix in groups) {
      for(k in seq_len(length(ix))[-1L]) {
        now <- ix[k]
        if(k>2L && ledger$day[ix[k-1L]]==ledger$day[ix[k-2L]]) next
        if(ledger$day[now]<=ledger$day[ix[k-1L]] || !is.finite(ledger$own_net[ix[k-1L]])) next
        count <- min(5L,k-1L)
        if(is.na(cnt[now])||cnt[now]!=count||is.na(mu[now])||ledger$own_count[now]!=count) next
        earlier <- if(k>2L) ix[seq.int(max(1L,k-5L),k-2L)] else integer()
        if(anyNA(raw[earlier,j])) next
        raw[ix[k-1L],j] <- mu[now]*count-sum(raw[earlier,j])
        ready[ix[k-1L],j] <- as.numeric(ledger$day[now])
      }
    }
  }
  cat('Recovered by metric for 2026:',colSums(is.finite(raw[ledger$year==2026,])),'of',sum(ledger$year==2026),'\n')
  # Offense produced and defense allowed are typically the same statistic in opposite rows.
  # Only mirror fields whose paired values independently agree essentially exactly.
  for(j in seq_along(fields)) {
    other <- if(j<=length(metrics)) j+length(metrics) else j-length(metrics)
    shared <- is.finite(raw[,j]) & is.finite(raw[paired,other])
    discrepancy <- mean(abs(raw[shared,j]-raw[paired[shared],other])<1e-6)
    if(is.finite(discrepancy) && discrepancy>.999) {
      src <- which(is.finite(ready[paired,other]) & (is.na(ready[,j])|ready[paired,other]<ready[,j]))
      # Fastest independently verified availability for mirrored values.
      raw[src,j] <- raw[paired[src],other]
      ready[src,j] <- ready[paired[src],other]
    }
    cat(fields[j],sum(shared),round(discrepancy,4),'\n')
  }
  ix_drive <- match(paste(d$game_id[ledger$g],teams[ledger$team]),paste(drive$game_id,drive$team))
  drive_fields <- c('adjusted_ppd','ppd_close','yards_per_play','turnover_rate','scoring_opp_rate','start','touchdown_rate')
  drive_raw <- as.matrix(drive[ix_drive,..drive_fields])
  obs <- cbind(raw, drive_raw,drive_raw[paired,])
  colnames(obs) <- c(fields,paste0('offense_drive_',drive_fields),paste0('defense_drive_',drive_fields))
  obs_ready <- cbind(ready,matrix(as.numeric(ledger$day)+1,nrow(ledger),2*length(drive_fields)))
  obs_ready[!is.finite(obs)] <- Inf
  stopifnot(all(!is.finite(obs_ready)|obs_ready>as.numeric(ledger$day)))
  P <- ncol(obs)
  years <- sort(unique(d$season))
  talent_z <- numeric(nrow(ledger))
  for(y in years) {
    ix <- which(ledger$year==y)
    one <- ix[!duplicated(ledger$team[ix])]
    mu <- mean(ledger$own_tal[one],na.rm=TRUE)
    sig <- max(1,sd(ledger$own_tal[one],na.rm=TRUE),na.rm=TRUE)
    talent_z[ix] <- (ledger$own_tal[ix]-mu)/sig
  }
  talent_z[is.na(talent_z)] <- 0
  # Opponent score strength computed before the game being adjusted.
  rate <- rep(0,n)
  strength <- numeric(nrow(ledger))
  for(y in years) {
    iy <- which(ledger$year==y)
    one <- iy[!duplicated(ledger$team[iy])]
    prior <- numeric(n); prior[ledger$team[one]] <- 8*talent_z[one]
    rate <- .62*rate + .38*prior
    for(i in split(iy,ledger$day[iy])) {
      strength[i] <- rate[ledger$team[i]]
      err <- ledger$own_net[i]-rate[ledger$team[i]]+rate[ledger$opp[i]]
      up <- rowsum(ifelse(is.finite(err),.17*pmin(36,pmax(-36,err)),0),ledger$team[i],reorder=FALSE)
      rate[as.integer(rownames(up))] <- rate[as.integer(rownames(up))]+up[,1]
    }
  }
  opp_strength <- strength[paired]/10
  # Fit the adjustment on earlier seasons, controlling for own talent and Elo.
  fits <- function(ix, j) {
    ix <- ix[is.finite(obs[ix,j])]
    if(length(ix)<30L) return(rep(0,nrow(ledger)))
    v <- cbind(1,ledger$hfa,talent_z,talent_z[paired],strength/10,opp_strength)
    b <- solve(crossprod(v[ix,])+diag(c(.001,40,100,100,100,100)),crossprod(v[ix,],obs[ix,j]))
    other <- c(2,4,6)
    drop(v[,other,drop=FALSE]%*%b[other])
  }
  contexts <- 'both'
  windows <- c('last5','decay','prior')
  output_names <- as.vector(outer(as.vector(outer(contexts,windows,paste,sep='_')),colnames(obs),paste,sep='_'))
  out <- matrix(NA_real_,m,length(output_names),dimnames=list(NULL,output_names))
  ns <- nrow(ledger)
  for(y in years) {
    gi <- which(d$season==y)
    li <- which(ledger$year==y)
    prev <- which(ledger$year==y-1)
    train <- which(ledger$year<y)
    adj <- list(obs-vapply(seq_len(P),function(j)fits(train,j),numeric(ns)))
    by_team <- split(li,ledger$team[li])
    prev_by <- split(prev,ledger$team[prev])
    avg <- function(arr, rows, today, decay) {
      if(!length(rows)) return(rep(NA_real_,P))
      a <- arr[rows,,drop=FALSE]
      good <- is.finite(a) & obs_ready[rows,,drop=FALSE]<=today
      a[!good] <- 0
      w <- good*decay
      v <- colSums(a*w)/colSums(w)
      v[!is.finite(v)] <- NA_real_
      v
    }
    for(block in split(gi,d$day[gi])) {
      today <- as.numeric(d$day[block[1]])
      lookup <- new.env(hash=TRUE,parent=emptyenv())
      for(team in unique(c(h[block],a[block]))) {
        ids <- by_team[[as.character(team)]]
        ids <- ids[as.numeric(ledger$day[ids])<today]
        # Every team's rows are in ascending kickoff-day order.
        rec <- tail(ids,5L)
        prev_ids <- prev_by[[as.character(team)]]
        weights <- 2^(-(today-as.numeric(ledger$day[ids]))/35)
        vals <- lapply(adj,function(mat) cbind(avg(mat,rec,today,1),avg(mat,ids,today,weights),
                                               avg(mat,prev_ids,today,1)))
        assign(as.character(team),as.vector(do.call(cbind,lapply(seq_along(windows),function(i)
          do.call(cbind,lapply(vals,function(x) x[,i]))[,,drop=FALSE]))),envir=lookup)
      }
      for(g in block) out[g,] <- as.vector(t(matrix(get(as.character(h[g]),lookup)-get(as.character(a[g]),lookup),nrow=P)))
    }
    cat('Feature year',y,'complete\n'); flush(stdout())
  }
  res <- cbind(d[,.(game_id)],as.data.table(out))
  stopifnot(identical(res$game_id,d$game_id),nrow(res)==nrow(d))
  res
}
