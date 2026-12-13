library(data.table)

normalize_team <- function(x) gsub("[^a-z0-9]","",tolower(x))
mean_available <- function(x) if(any(is.finite(x))) mean(x[is.finite(x)]) else NA_real_

pull_neon <- function(end_year,start_year=2015L,as_of,allow_tbd_history=FALSE) {
  stopifnot(is.finite(end_year),is.finite(start_year),end_year>=start_year)
  db <- DBI::dbConnect(RPostgres::Postgres())
  on.exit(DBI::dbDisconnect(db))
  DBI::dbExecute(db,"SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
  query <- function(sql) as.data.table(DBI::dbGetQuery(db,sql,params=list(as.integer(start_year-1L),as.integer(end_year))))
  fbs <- "lower(g.homeclassification)='fbs' and lower(g.awayclassification)='fbs'"
  games <- query(paste(
   "select g.id::text as game_id,g.season,g.week,lower(coalesce(g.seasontype,'regular')) as season_type,",
   "g.startdate as kickoff,g.hometeam as home_team,g.awayteam as away_team,g.homeconference as home_conference,",
   "g.awayconference as away_conference,g.homepoints,g.awaypoints,g.completed IS TRUE AS completed,
   coalesce(g.starttimetbd,false) AS time_tbd,coalesce(g.neutralsite,false)::int as neutral_site",
   "from public.game_data g where",fbs,
   "and g.season between $1 and $2",
   "and g.startdate is not null"))
  stopifnot(!anyDuplicated(games$game_id))
  games[, day:=as.IDate(as.Date(kickoff,tz="America/New_York"))]
  games[, actual_day:=day]
  games[, valid_result:=completed & (!time_tbd | allow_tbd_history) & is.finite(homepoints) & is.finite(awaypoints) &
                          homepoints>=0 & awaypoints>=0 & homepoints!=awaypoints &
                          (season<end_year | day<as_of)]
  games <- games[season==end_year | valid_result]
  games[, actual_home_margin:=ifelse(valid_result,homepoints-awaypoints,NA_real_)]
  games[valid_result == FALSE,`:=`(homepoints=NA_real_,awaypoints=NA_real_)]
  games[season==end_year,day:=pmin(day,as_of)]
  games[,feature_cutoff:=day]
  stats <- as.vector(outer(c("offense_","defense_"),c("ppa","successrate","explosiveness",
    "passingplays_ppa","rushingplays_ppa","stuffrate"),paste0))
  x <- query(paste("select gs.game_id::text as game_id,gs.team,",paste(paste0("gs.",stats),collapse=","),
    "from public.team_advanced_game_stats gs join public.game_data g on g.id=gs.game_id and g.season=gs.season",
    "where",fbs,"and g.season between $1 and $2 and gs.team in(g.hometeam,g.awayteam)"))
  if(anyDuplicated(x[,.(game_id,team)])) stop("Resolve duplicate advanced stat rows.")
  x <- merge(x,games[valid_result == TRUE,.(game_id,season,day,kickoff)],by="game_id")
  setorder(x,team,day,kickoff,game_id)
  h <- split(x,x$team)
  tal <- unique(query("select year as season,team,talent from public.team_talent_composite where year between $1 and $2"))
  stopifnot(!anyDuplicated(tal[,.(season,team)]))
  for(side in c("home","away")) {
    teams <- games[[paste0(side,"_team")]]
    tal_i <- match(paste(games$season,teams),paste(tal$season,tal$team))
    set(games,j=paste0(side,"_talent"),value=tal$talent[tal_i])
    summaries <- lapply(seq_len(nrow(games)),function(i) {
      hist <- h[[teams[i]]]
      prepare <- function(s) {
        m <- vapply(stats,function(field) mean_available(s[[field]]),numeric(1))
        missing <- vapply(stats,function(field) sum(is.finite(s[[field]])),integer(1))
        c(games=nrow(s),m,setNames(missing,paste0(stats,"_n")))
      }
      if(is.null(hist)) hist <- x[0]
      earlier <- hist[day<games$day[i]]
      recent <- tail(earlier[season==games$season[i]],5L)
      prior <- earlier[season==games$season[i]-1L]
      c(setNames(prepare(recent),paste0("last5_",names(prepare(recent)))),
        setNames(prepare(prior),paste0("prior_",names(prepare(prior)))))
    })
    cols <- as.data.table(do.call(rbind,summaries))
    setnames(cols,paste0(side,"_",names(cols)))
    games <- cbind(games,cols)
  }
  games <- games[season>=start_year]
  setorder(games,season,day,game_id)
  games
}

new_cfbd_reader <- function(cache="cache",limit=400L,active_season) {
  if(!nzchar(Sys.getenv("CFBD_API_KEY"))) {
    message("Using the CFBD cache. Uncached requests require CFBD_API_KEY.")
  }
  dir.create(cache,showWarnings=FALSE,recursive=TRUE)
  calls <- 0L
  function(endpoint,query) {
    tag <- gsub("[^a-zA-Z0-9_.-]","_",paste(endpoint,paste(names(query),unlist(query),sep="-",collapse="_"),sep="__"))
    # A same-day retry reuses the response. Prior seasons keep stable source snapshots.
    suffix <- if(query$year==active_season) paste0("__",format(Sys.Date(),"%Y-%m-%d")) else ""
    path <- file.path(cache,paste0(tag,suffix,".json"))
    if(nzchar(suffix)) {
      old <- list.files(cache,pattern=paste0("^",tag,"__[0-9-]+[.]json$"),full.names=TRUE)
      unlink(setdiff(old,path))
    }
    if(file.exists(path)) return(jsonlite::fromJSON(path,simplifyVector=FALSE))
    key <- Sys.getenv("CFBD_API_KEY")
    if(!nzchar(key)) stop("Set CFBD_API_KEY locally for uncached requests.")
    if(calls>=limit) stop("This run reached its ",limit,"-request limit. Earlier responses are cached.")
    req <- httr2::request(paste0("https://api.collegefootballdata.com/",endpoint))
    req <- do.call(httr2::req_url_query,c(list(req),query))
    req <- httr2::req_auth_bearer_token(req,key)
    req <- httr2::req_error(req,is_error=function(resp) FALSE)
    calls <<- calls+1L
    res <- httr2::req_perform(httr2::req_timeout(req,60))
    status <- httr2::resp_status(res)
    if(status!=200L) stop("CFBD ",endpoint," returned HTTP ",status,". Check entitlement, quota or query.")
    body <- httr2::resp_body_string(res)
    if(!startsWith(trimws(body),"[")) stop("Expected a JSON array for ",endpoint)
    rows <- jsonlite::fromJSON(body,simplifyVector=FALSE)
    writeLines(body,path,useBytes=TRUE)
    rows
  }
}

pull_coach_changes <- function(d,read_cfbd,max_year=max(d$season)) {
  coaches <- rbindlist(lapply(sort(unique(d$season[d$season<=max_year])),function(year) {
    rows <- read_cfbd("coaches",list(year=year))
    rbindlist(lapply(rows,function(coach) {
      if(is.null(coach$hireDate)||is.null(coach$id)) return(NULL)
      rbindlist(lapply(coach$seasons,function(record) {
        if(is.null(record$school)||is.null(record$year)) return(NULL)
        data.table(year=as.integer(record$year),team=normalize_team(record$school),
                   coach=as.character(coach$id),hire=as.IDate(substr(coach$hireDate,1,10)))
      }))
    }))
  }))
  coaches <- unique(coaches[!is.na(hire)])
  if(!nrow(coaches)) stop("No coaches had usable hire dates. Supply an archived coach_differences.csv.")
  cohorts <- split(coaches,paste(coaches$year,coaches$team))
  get_team <- function(team,year,day) {
    key <- normalize_team(team)
    now <- cohorts[[paste(year,key)]]
    prev <- cohorts[[paste(year-1L,key)]]
    now <- if(!is.null(now)) now[hire<day] else NULL
    if(is.null(now)||!nrow(now)) return(rep(NA_real_,3))
    driver <- now[order(hire,coach)][.N]
    id <- driver$coach
    tenure <- if(year<=2015) 0L else sum(vapply(2015:(year-1L),function(t)
      id %in% cohorts[[paste(t,key)]]$coach,logical(1)))
    c(if(!is.null(prev)) as.numeric(!id%in%prev$coach) else NA_real_,
      as.numeric(driver$hire>=as.IDate(sprintf("%d-08-01",year))),tenure)
  }
  out <- t(vapply(seq_len(nrow(d)),function(i)
    get_team(d$home_team[i],d$season[i],d$day[i])-get_team(d$away_team[i],d$season[i],d$day[i]),numeric(3)))
  colnames(out) <- c("diff_coach_change","diff_coach_inseason_change","diff_coach_tenure")
  cbind(d[,.(game_id)],as.data.table(out))
}

pull_drive_summaries <- function(d,read_cfbd) {
  season_weeks <- unique(d[valid_result == TRUE,.(season,season_type,week)])
  season_weeks <- season_weeks[is.finite(week)]
  rows <- rbindlist(lapply(seq_len(nrow(season_weeks)),function(i) {
    w <- season_weeks[i]
    a <- read_cfbd("drives",list(year=w$season,seasonType=w$season_type,week=w$week,classification="fbs"))
    fields <- c("gameId","id","offense","startPeriod","plays","driveResult","startOffenseScore",
                "startDefenseScore","startYardsToGoal","yards")
    rbindlist(lapply(a,function(r) as.list(setNames(lapply(fields,function(nm)
      if(is.null(r[[nm]])) NA else r[[nm]]),fields))))
  }),fill=TRUE)
  rows[,game_id:=as.character(gameId)]
  stopifnot(nrow(rows)>0)
  rows <- unique(rows[game_id %chin% d$game_id],by=c("game_id","id"))
  rows <- rows[startPeriod %in% 1:4 & is.finite(plays) & plays>0 &
    !toupper(driveResult) %in% c("UNCATEGORIZED","KICKOFF","END OF GAME","END OF HALF")]
  rows[,team:=normalize_team(offense)]
  home <- d[,.(game_id,key=normalize_team(home_team),canonical=home_team)]
  away <- d[,.(game_id,key=normalize_team(away_team),canonical=away_team)]
  sides <- rbind(home,away)
  rows[,team:=sides$canonical[match(paste(game_id,team),paste(sides$game_id,sides$key))]]
  rows <- rows[!is.na(team)]
  rows[,start:=ifelse(between(startYardsToGoal,0,100),startYardsToGoal,NA_real_)]
  rows[,points:=fcase(driveResult %in% c("TD","END OF HALF TD","END OF GAME TD"),7,driveResult=="FG",3,default=0)]
  rows[,adjusted:=points+.034*(start-72)]
  rows[,close:=abs(fcoalesce(as.numeric(startOffenseScore),0)-fcoalesce(as.numeric(startDefenseScore),0))<=ifelse(startPeriod==4,17,24)]
  rows[,.(n=.N,adjusted_ppd=mean_available(adjusted),ppd_close=mean_available(adjusted[close]),
          start=mean_available(start), yards_per_play=sum(fcoalesce(as.numeric(yards),0))/sum(plays),
          turnover_rate=mean(grepl("^(INT|FUMBLE)",driveResult)&!grepl("RETURN",driveResult)),
          scoring_opp_rate=NA_real_,touchdown_rate=mean(points==7)),by=.(game_id,team)]
}
