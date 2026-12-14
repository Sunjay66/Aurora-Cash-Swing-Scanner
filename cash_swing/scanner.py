import json, os, warnings
from datetime import datetime
from io import StringIO
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")
IST=ZoneInfo("Asia/Kolkata")
URL="https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
HEADERS={"User-Agent":"Mozilla/5.0","Referer":"https://www.niftyindices.com/"}
CAPITAL=float(os.getenv("CASH_PORTFOLIO_CAPITAL","1000000"))
RISK_PCT=float(os.getenv("CASH_RISK_PER_TRADE_PCT","1.0"))
ALLOC_PCT=float(os.getenv("CASH_MAX_STOCK_ALLOCATION_PCT","20.0"))

def safe(v):
    if isinstance(v,dict): return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [safe(x) for x in v]
    if v is None or pd.isna(v): return None
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(np.floating,float)): return float(v) if np.isfinite(v) else None
    if isinstance(v,(pd.Timestamp,datetime)): return v.isoformat()
    if isinstance(v,(np.bool_,)): return bool(v)
    return v

def indicators(f):
    d=f.copy().sort_index()
    for p in (9,20,55): d[f"EMA{p}"]=d.Close.ewm(span=p,adjust=False).mean()
    prev=d.Close.shift()
    tr=pd.concat([d.High-d.Low,(d.High-prev).abs(),(d.Low-prev).abs()],axis=1).max(axis=1)
    d["ATR14"]=tr.rolling(14).mean()
    # Wilder's 14-period Directional Movement Index and ADX.
    up=d.High.diff()
    down=-d.Low.diff()
    plus_dm=up.where((up>down)&(up>0),0.0)
    minus_dm=down.where((down>up)&(down>0),0.0)
    smooth_tr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    plus_di=100*plus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/smooth_tr
    minus_di=100*minus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/smooth_tr
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    d["PLUS_DI14"]=plus_di
    d["MINUS_DI14"]=minus_di
    d["ADX14"]=dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d["CROSS_920"]=(d.EMA9>d.EMA20)&(d.EMA9.shift()<=d.EMA20.shift())
    d["CROSS_2055"]=(d.EMA20>d.EMA55)&(d.EMA20.shift()<=d.EMA55.shift())
    d["EMA9_EXIT"]=(d.Close<d.EMA9)
    return d

def entry_assessment(d, ix):
    row=d.iloc[ix]
    adx=float(row.ADX14) if pd.notna(row.ADX14) else np.nan
    pdi=float(row.PLUS_DI14) if pd.notna(row.PLUS_DI14) else np.nan
    mdi=float(row.MINUS_DI14) if pd.notna(row.MINUS_DI14) else np.nan
    prev=d.iloc[ix-1] if ix>0 else None
    prev_adx=float(prev.ADX14) if prev is not None and pd.notna(prev.ADX14) else np.nan
    prev_pdi=float(prev.PLUS_DI14) if prev is not None and pd.notna(prev.PLUS_DI14) else np.nan
    prev_mdi=float(prev.MINUS_DI14) if prev is not None and pd.notna(prev.MINUS_DI14) else np.nan
    adx_prior=float(d.iloc[ix-3].ADX14) if ix>=3 and pd.notna(d.iloc[ix-3].ADX14) else np.nan
    adx_rising=bool(np.isfinite(adx) and np.isfinite(adx_prior) and adx>adx_prior)
    adx_change=adx-prev_adx if np.isfinite(adx) and np.isfinite(prev_adx) else np.nan
    vol=float(row.Volume) if "Volume" in d.columns and pd.notna(row.get("Volume")) else np.nan
    vol_avg=float(d.iloc[max(0,ix-20):ix].Volume.mean()) if "Volume" in d.columns and ix>0 else np.nan
    rvol=vol/vol_avg if np.isfinite(vol) and np.isfinite(vol_avg) and vol_avg>0 else np.nan
    prior_high=float(d.iloc[max(0,ix-5):ix].High.max()) if ix>0 else np.nan
    breakout=bool(np.isfinite(prior_high) and float(row.Close)>prior_high)
    bullish_di=bool(np.isfinite(pdi) and np.isfinite(mdi) and pdi>mdi)
    di_cross_up=bool(bullish_di and np.isfinite(prev_pdi) and np.isfinite(prev_mdi) and prev_pdi<=prev_mdi)
    di_cross_down=bool((not bullish_di) and np.isfinite(prev_pdi) and np.isfinite(prev_mdi) and prev_pdi>prev_mdi)

    reasons=[]
    if not np.isfinite(adx):
        reasons.append("ADX(14) data is unavailable, so trend strength cannot yet be assessed.")
    elif adx<20:
        reasons.append(f"ADX(14) is {adx:.2f}, below 20, indicating a weak trend with limited directional strength.")
    elif adx<=25:
        reasons.append(f"ADX(14) is {adx:.2f}; it has not crossed above 25, so the trend has not entered the stronger-trend zone.")
    else:
        reasons.append(f"ADX(14) is {adx:.2f}, above 25, indicating an established trend.")
    if np.isfinite(adx_change):
        if adx_change>0: reasons.append(f"ADX is rising versus the previous session by {adx_change:.2f}, showing improving trend strength.")
        elif adx_change<0: reasons.append(f"ADX is falling versus the previous session by {abs(adx_change):.2f}, showing weakening trend strength.")
        else: reasons.append("ADX is unchanged versus the previous session.")
    if bullish_di:
        if di_cross_up:
            reasons.append("+DI has crossed above -DI today, indicating a fresh bullish directional shift.")
        else:
            reasons.append(f"+DI ({pdi:.2f}) is above -DI ({mdi:.2f}), indicating bullish directional bias, although this is not a fresh crossover today.")
    elif np.isfinite(pdi) and np.isfinite(mdi):
        if di_cross_down:
            reasons.append(f"+DI ({pdi:.2f}) has crossed below -DI ({mdi:.2f}), indicating a bearish directional shift.")
        else:
            reasons.append(f"+DI ({pdi:.2f}) is below -DI ({mdi:.2f}); bullish directional confirmation is absent.")
    else:
        reasons.append("Directional Indicator readings are unavailable.")
    if np.isfinite(rvol):
        if rvol>=1.2: reasons.append(f"Relative volume is {rvol:.2f}x the preceding 20-session average, showing supportive participation.")
        elif rvol<1.0: reasons.append(f"Relative volume is only {rvol:.2f}x the preceding 20-session average; participation is weak.")
        else: reasons.append(f"Relative volume is {rvol:.2f}x the preceding 20-session average, below the 1.2x confirmation threshold.")
    else:
        reasons.append("Relative volume could not be calculated because volume data is unavailable.")
    if breakout:
        reasons.append("The close is above the previous five-session high, confirming a short-term price breakout.")
    else:
        reasons.append("The close has not moved above the previous five-session high; a price breakout is not yet confirmed.")

    if np.isfinite(adx) and adx>25 and adx_rising and bullish_di and np.isfinite(rvol) and rvol>=1.2 and breakout:
        label="FAVOURABLE"
    elif (not np.isfinite(adx)) or adx<20 or not bullish_di:
        label="AVOID / DEFER"
    else:
        label="WAIT FOR CONFIRMATION"
    return {"entry_assessment":label,"assessment_reason":" ".join(reasons),
            "adx14_signal":round(adx,2) if np.isfinite(adx) else None,
            "plus_di14_signal":round(pdi,2) if np.isfinite(pdi) else None,
            "minus_di14_signal":round(mdi,2) if np.isfinite(mdi) else None,
            "adx_rising":adx_rising,"relative_volume":round(rvol,2) if np.isfinite(rvol) else None,
            "breakout_5d":breakout,"di_crossover_up":di_cross_up,"di_crossover_down":di_cross_down}

def main():
    os.makedirs("cash_swing/data/stocks",exist_ok=True); os.makedirs("cash_swing/reports",exist_ok=True)
    # Use the repository's maintained Nifty 200 constituent file.
    # This avoids unstable HTML/CSV responses from the external index website.
    universe_path="cash_swing/data/nifty200_universe.csv"
    u=pd.read_csv(universe_path)
    u.columns=[str(c).strip() for c in u.columns]
    if "Symbol" not in u.columns:
        raise RuntimeError("Maintained Nifty 200 universe file has no Symbol column")
    u["Symbol"]=u.Symbol.astype(str).str.strip().str.upper()
    u=u[u.Symbol.str.fullmatch(r"[A-Z0-9&-]+",na=False)].drop_duplicates("Symbol")
    if len(u)!=200:
        raise RuntimeError(f"Maintained Nifty 200 universe contains {len(u)} valid unique symbols; expected exactly 200")
    tickers=[x+".NS" for x in u.Symbol]
    # Download in small batches: a single 200-symbol Yahoo request can silently
    # omit many tickers under throttling or response-size limits.
    frames={}; download_errors={}
    for offset in range(0,len(tickers),15):
        batch=tickers[offset:offset+15]
        try:
            block=yf.download(tickers=batch,period="3y",interval="1d",auto_adjust=True,
                              group_by="ticker",threads=False,progress=False)
            if block is not None and not block.empty:
                if isinstance(block.columns,pd.MultiIndex):
                    for ticker in batch:
                        if ticker in block.columns.get_level_values(0):
                            frames[ticker]=block[ticker].copy()
                elif len(batch)==1:
                    frames[batch[0]]=block.copy()
        except Exception as exc:
            for ticker in batch: download_errors[ticker]=str(exc)
    # Retry every missing symbol individually, so missing batch output is not
    # mistaken for "no trading opportunity".
    for ticker in tickers:
        if ticker in frames: continue
        try:
            one=yf.download(tickers=ticker,period="3y",interval="1d",auto_adjust=True,
                            group_by="column",threads=False,progress=False)
            if one is not None and not one.empty:
                if isinstance(one.columns,pd.MultiIndex):
                    one.columns=one.columns.get_level_values(0)
                frames[ticker]=one.copy()
        except Exception as exc:
            download_errors[ticker]=str(exc)
    # Prefer NSE's official final bhavcopy for the latest session. Yahoo can lag
    # individual symbols (e.g. LTM) even when the overall market date is current.
    nse_latest=None
    from datetime import timedelta
    import zipfile
    from io import BytesIO
    for back in range(0,8):
        day=datetime.now(IST).date()-timedelta(days=back)
        ymd=day.strftime("%Y%m%d")
        url=f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
        try:
            resp=requests.get(url,headers=HEADERS,timeout=25)
            if resp.status_code!=200 or not resp.content: continue
            with zipfile.ZipFile(BytesIO(resp.content)) as zf:
                csv_name=next((n for n in zf.namelist() if n.lower().endswith(".csv")),None)
                if not csv_name: continue
                bh=pd.read_csv(zf.open(csv_name))
            bh.columns=[str(x).strip() for x in bh.columns]
            required={"TckrSymb","OpnPric","HghPric","LwPric","ClsPric"}
            if not required.issubset(set(bh.columns)): continue
            if "SctySrs" in bh.columns: bh=bh[bh["SctySrs"].astype(str).str.upper()=="EQ"]
            nse_latest=bh
            print(f"NSE official bhavcopy loaded: {day.isoformat()}")
            break
        except Exception as exc:
            print(f"NSE bhavcopy attempt {day.isoformat()} failed: {exc}")
    if nse_latest is not None:
        nse_latest=nse_latest.drop_duplicates("TckrSymb",keep="last").set_index("TckrSymb")
        for ticker in tickers:
            sym=ticker[:-3]
            if sym not in nse_latest.index or ticker not in frames: continue
            try:
                q=nse_latest.loc[sym]
                bar={"Open":float(q["OpnPric"]),"High":float(q["HghPric"]),
                     "Low":float(q["LwPric"]),"Close":float(q["ClsPric"])}
                if "TtlTradgVol" in q.index: bar["Volume"]=float(q["TtlTradgVol"])
                hist=frames[ticker].copy()
                hist.columns=[str(x).title() for x in hist.columns]
                hist.index=pd.to_datetime(hist.index).tz_localize(None)
                nse_day=pd.Timestamp(day)
                hist.loc[nse_day,list(bar.keys())]=list(bar.values())
                frames[ticker]=hist.sort_index()
            except Exception as exc:
                print(f"NSE latest-bar merge failed for {sym}: {exc}")
    names=dict(zip(u.Symbol,u.get("Company Name",u.Symbol)))
    fresh=[]; confirm=[]; running=[]; exits=[]; archive=[]; failed=[]; failed_details={}; dates=[]; processed=[]; close_snapshot=[]
    for ticker in tickers:
        sym=ticker[:-3]
        try:
            if ticker not in frames:
                raise ValueError("No daily OHLC data returned after batch and individual retry: "+download_errors.get(ticker,"no response"))
            f=frames[ticker].copy()
            f.columns=[str(c).title() for c in f.columns]
            f=f[[c for c in ["Open","High","Low","Close","Volume"] if c in f.columns]].dropna(subset=["Open","High","Low","Close"])
            if len(f)<100: raise ValueError(f"Insufficient usable OHLC history: {len(f)} rows")
            d=indicators(f); dates.append(pd.Timestamp(d.index[-1]).strftime("%Y-%m-%d"))
            close_snapshot.append({"symbol":sym,"company":str(names.get(sym,sym)),"market_date":pd.Timestamp(d.index[-1]).strftime("%Y-%m-%d"),"latest_close":round(float(d.iloc[-1].Close),2),"latest_high":round(float(d.iloc[-1].High),2),"latest_low":round(float(d.iloc[-1].Low),2),"previous_close":round(float(d.iloc[-2].Close),2) if len(d)>1 else None})
            company=str(names.get(sym,sym)); setups=[]
            sigs=np.flatnonzero(d.CROSS_920.fillna(False).to_numpy())
            for ix in sigs:
                entry_ix=ix+1
                pending_entry=entry_ix>=len(d)
                if pending_entry and ix!=len(d)-1: continue
                sig=d.iloc[ix]; ent=d.iloc[ix] if pending_entry else d.iloc[entry_ix]
                entry=float(sig.Close if pending_entry else ent.Open); atr=float(sig.ATR14) if pd.notna(sig.ATR14) else np.nan
                if not np.isfinite(atr) or atr<=0 or entry<=0: continue
                stop=entry-1.25*atr; risk=entry-stop
                stage2_ix=None
                for j in range(len(d) if pending_entry else entry_ix,len(d)):
                    if bool(d.iloc[j].CROSS_2055) and float(d.iloc[j].EMA9)>float(d.iloc[j].EMA20):
                        stage2_ix=j; break
                second_entry=None
                if stage2_ix is not None and stage2_ix+1<len(d):
                    second_entry=float(d.iloc[stage2_ix+1].Open)
                qty1=max(0,min(int((CAPITAL*RISK_PCT/100*.25)//risk),int((CAPITAL*ALLOC_PCT/100*.25)//entry)))
                qty2=0
                if second_entry and second_entry>0:
                    qty2=max(0,min(int((CAPITAL*RISK_PCT/100*.75)//risk),int((CAPITAL*ALLOC_PCT/100*.75)//second_entry)))
                total=qty1+qty2
                avg=((qty1*entry+qty2*(second_entry or 0.0))/total) if total else entry
                target=avg+2*risk
                stop_date=None; ema_exit_signal=None; exit_date=None; exit_price=None; target_hit=False
                start=entry_ix
                for j in range(start,len(d)):
                    bar=d.iloc[j]; op,hi,lo,cl=map(float,(bar.Open,bar.High,bar.Low,bar.Close))
                    if op<=stop: stop_date=pd.Timestamp(d.index[j]).strftime("%Y-%m-%d"); exit_price=op; exit_date=stop_date; break
                    if lo<=stop: stop_date=pd.Timestamp(d.index[j]).strftime("%Y-%m-%d"); exit_price=stop; exit_date=stop_date; break
                    if hi>=target: target_hit=True
                    if cl<float(bar.EMA9):
                        ema_exit_signal=pd.Timestamp(d.index[j]).strftime("%Y-%m-%d")
                        if j+1<len(d):
                            exit_date=pd.Timestamp(d.index[j+1]).strftime("%Y-%m-%d"); exit_price=float(d.iloc[j+1].Open)
                        break
                last=d.iloc[-1]; latest_date=pd.Timestamp(d.index[-1]).strftime("%Y-%m-%d")
                if stop_date or ema_exit_signal:
                    state="CLOSED"
                elif target_hit: state="TWO_R"
                else: state="OPEN"
                # Active opportunities must show a live assessment based on the
                # latest completed session. Completed/archived trades retain the
                # assessment that applied on their original signal date.
                assessment_ix=(len(d)-1) if state=="OPEN" else ix
                assessment=entry_assessment(d,assessment_ix)
                assessment_updated_date=pd.Timestamp(d.index[assessment_ix]).strftime("%Y-%m-%d")
                row={"symbol":sym,"company":company,**assessment,
                     "assessment_updated_date":assessment_updated_date,
                     "assessment_basis":"latest_completed_session" if state=="OPEN" else "original_signal_date",
                     "signal_date":pd.Timestamp(sig.name).strftime("%Y-%m-%d"),
                     "entry_date":"NEXT SESSION (PENDING)" if pending_entry else pd.Timestamp(ent.name).strftime("%Y-%m-%d"),"entry_price":round(entry,2),
                     "atr14":round(atr,2),"initial_stop":round(stop,2),"stage2_signal_date":pd.Timestamp(d.index[stage2_ix]).strftime("%Y-%m-%d") if stage2_ix is not None else None,
                     "stage2_entry_date":pd.Timestamp(d.index[stage2_ix+1]).strftime("%Y-%m-%d") if stage2_ix is not None and stage2_ix+1<len(d) else None,
                     "stage2_entry_price":round(second_entry,2) if second_entry else None,"quantity_stage1":qty1,"quantity_stage2":qty2,
                     "weighted_entry":round(avg,2),"risk_per_share":round(risk,2),"target_2r":round(target,2),
                     "latest_close":round(float(last.Close),2),"latest_date":latest_date,
                     "unrealised_return_pct":round((float(last.Close)/avg-1)*100,2),"target_2r_touched":bool(target_hit),
                     "hard_stop_date":stop_date,"ema9_exit_signal_date":ema_exit_signal,"exit_date":exit_date,"exit_price":round(exit_price,2) if exit_price is not None else None,
                     "status":state,"sessions_held":int(len(d)-entry_ix)}
                setups.append(row)
            if not setups:
                # Valid data, fully scanned, but no qualifying EMA setup.
                processed.append(sym)
                continue
            # Keep the latest non-overlapping signal; archive all older completed setups.
            setups.sort(key=lambda x:x["signal_date"])
            for row in setups[:-1]:
                archive.append(row)
            row=setups[-1]
            if row["status"]=="CLOSED":
                latest_day=dates[-1]
                is_today_alert=(row.get("hard_stop_date")==latest_day or row.get("ema9_exit_signal_date")==latest_day)
                if is_today_alert: exits.append(row)
                else: archive.append(row)
            elif row["status"]=="TWO_R":
                # Completed at 2R; move to archive, not active opportunities.
                archive.append(row)
            else:
                # Second-stage crossover is a same-day confirmatory alert only.
                if row["stage2_signal_date"]==dates[-1]: confirm.append(row)
                elif row["signal_date"]==dates[-1]: fresh.append(row)
                else: running.append(row)
            adx_history=[{"date":pd.Timestamp(idx).strftime("%Y-%m-%d"),"adx14":round(float(d.loc[idx,"ADX14"]),2),"plus_di14":round(float(d.loc[idx,"PLUS_DI14"]),2),"minus_di14":round(float(d.loc[idx,"MINUS_DI14"]),2)} for idx in d.tail(5).index if pd.notna(d.loc[idx,"ADX14"]) and pd.notna(d.loc[idx,"PLUS_DI14"]) and pd.notna(d.loc[idx,"MINUS_DI14"])]
            stock={"symbol":sym,"company":company,"market_date":dates[-1],"adx_last_5_sessions":adx_history,"setups":setups[::-1]}
            with open(f"cash_swing/data/stocks/{sym}.json","w",encoding="utf-8") as fp: json.dump(safe(stock),fp,indent=2)
            processed.append(sym)
        except Exception as e:
            print(f"FAILED {sym}: {e}"); failed.append(sym); failed_details[sym]=str(e)
    failed_set=set(failed)
    processed_set=set(processed)-failed_set
    opportunity_symbols=set(x["symbol"] for x in fresh+confirm+running+exits+archive)
    market_date=max(dates) if dates else None
    payload={"scanner":"Aurora Cash Swing Scanner","version":"2.2 EMA coverage audit","universe":"Nifty 200","market_date":market_date,
      "generated_at_ist":datetime.now(IST).isoformat(),"stocks_in_universe":len(u),"stocks_scanned":len(processed_set),
      "stocks_with_no_qualifying_opportunity":len(processed_set-opportunity_symbols),
      "processed_symbols":sorted(processed_set),"failed_count":len(failed_set),
      "failed_symbols":sorted(set(failed)),"failed_details":failed_details,"fresh_entries":fresh,"confirmatory_signals":confirm,"running_opportunities":running,
      "running_trades":[],"exit_alerts":exits,"two_r_achieved": [],
      "trade_archive":archive,"entry_rule":"Stage 1: EMA 9 crosses above EMA 20; planned first tranche 25% at next session open. Stage 2: EMA 20 crosses above EMA 55 while EMA 9 remains above EMA 20; planned remaining 75% at next session open.",
      "risk_rule":"Initial hard stop = first entry price minus 1.25 x simple ATR14; stop is fixed. 2R target is based on weighted average entry and initial per-share risk. Maximum planned risk 1% of portfolio; maximum stock allocation 20%.",
      "exit_rule":"Hard stop intraday; EMA 9 close-below is an exit alert for next session open. Same-day stop/target collision resolves stop-first. No automatic time exit.",
      "notes":"All scanner records are hypothetical opportunities, not user-owned trades. Actual Running Trades remains empty until manually entered. Opportunities reaching 2R are completed and moved to Trade Archive."}
    with open("cash_swing/data/close_snapshot.json","w",encoding="utf-8") as fp: json.dump(safe({"market_date":market_date,"generated_at_ist":payload["generated_at_ist"],"stocks":close_snapshot}),fp,indent=2,ensure_ascii=False)
    with open("cash_swing/data/latest.json","w",encoding="utf-8") as fp: json.dump(safe(payload),fp,indent=2,ensure_ascii=False)
    pd.DataFrame(fresh+confirm+running+exits+archive).to_csv("cash_swing/reports/ema_opportunities.csv",index=False)
    print(f"EMA scan complete: {market_date}; processed {payload['stocks_scanned']}/{len(u)}; failed {payload['failed_count']}; fresh {len(fresh)}; confirm {len(confirm)}; running {len(running)}; exits {len(exits)}")
    if failed: print("FAILED SYMBOL DETAILS: "+json.dumps(failed_details,ensure_ascii=False))
if __name__=="__main__": main()
