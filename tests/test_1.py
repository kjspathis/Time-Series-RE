from nyisotoolkit import NYISOData, NYISOStat, NYISOVis

#df = NYISOData(dataset='load_h', year='2019').df 
df = NYISOData(dataset='lbmp_dam_h', year='2019').df # year argument in local time, but returns dataset in UTC

#If you need to work with data in local time, then convert time zone
df = df.tz_convert('US/Eastern')
nyc_prices = df[('LBMP ($/MWHr)', 'N.Y.C.')]

print(nyc_prices.values)

##########################################################################

# load_h	                hourly	        day-ahead load by NYISO region
# load_5m	                5-min	        real-time load by NYISO region
# load_forecast_h	        hourly	        load forecast by NYISO region
# fuel_mix_5m	            5-min	        real-time aggregated fuel mix data
# interface_flows_5m    	5-min	        real-time flows between regions
# lbmp_dam_h	            hourly	        day-ahead zonal Locational Based Marginal Price (LBMP)
# lbmp_rt_5m	            5-min	        real-time zonal LBMP
# lbmp_dam_h_refbus	        hourly	        day-ahead reference bus marginal cost of energy
# lbmp_rt_h_refbus	        hourly	        time weighted average rt reference bus marginal cost of energy
# asp_rt	                5-min	        real-time zonal ancillary service prices
# asp_dam	                hourly	        day-ahead zonal ancillary service prices