from rich.pretty import pprint
from prometheus_api_client import PrometheusConnect

# Custom variables
PROM_SERVER = "http://localhost:9090"
SDA_TEMP = "smartmon_temperature_celsius_raw_value"

# Connect to Prometheus
prom = PrometheusConnect(url=PROM_SERVER, disable_ssl=True)

# See all available metrics
all_metrics = prom.all_metrics()
pprint(all_metrics)

# Print the current temperature
current_temp = prom.get_current_metric_value(metric_name=SDA_TEMP)[0]["value"][1]
pprint(f"Current SDA Temperature: {current_temp} C")