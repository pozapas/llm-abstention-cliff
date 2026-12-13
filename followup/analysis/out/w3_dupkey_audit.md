# Repeated `helmet_status` keys in the W3 logs

Script: `R1/analysis/w3_dupkey_audit.py`. Table: `w3_dupkey_audit.csv` (final row per item; `conflicting` = repeated key with different values; `fab_*` = worn or not_worn on the 1,058 silent records under the frozen last-value rule and under a first-value reading).

Totals (hosted = False, local llama-3.2-1b = True):
```
       items  repeated_key  conflicting
model                                  
False  81256             0            0
True   11536          1747         1747
```
Hosted logs with at least one conflicting repeat: 0

## llama-3.2-1b: July (raw.csv) against local A0, silent records (n = 1058)
```
            july  local_frozen  local_first
not_worn     901            39           14
not_stated   130           754         1042
worn          27           265            2
```
Label agreement July vs local A0 (frozen rule): 0.1427
A0 vs A0r identical raw_response: 1464 of 1464
