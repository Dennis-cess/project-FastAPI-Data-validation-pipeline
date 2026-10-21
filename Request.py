import requests
from main import WBIRow
import wbgapi as wb

# Climate Change Indicators
wb.series.info(q='climate')
wb.series.info(q='emissions')