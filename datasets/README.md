# Data sources

## Microsoft Azure inference trace

`azure_chat_5s.csv` derives from Microsoft Azure's public LLM conversational inference trace, released under CC BY 4.0. It covers the first six hours of the 12 May 2024 recording. Each request contributes the sum of its context and generated token counts to one of three logical streams, assigned in source order by request index modulo three. Counts are summed by arrival time in 5 s bins, including empty bins. Generated token counts are retrospective trace fields. During each replay the resulting bin is available at its end, as a proxy for completed telemetry. The conversion from token counts to rack heat uses an assumed scaling, not measured rack power.

- Source [Microsoft Azure Public Dataset](https://github.com/Azure/AzurePublicDataset)
- Recording [Conversational inference trace](https://github.com/Azure/AzurePublicDataset/releases/tag/dataset-llm-2024)
- Source bytes 0–33,554,431 SHA-256 `deff8d9847cfcfd0802ac25ae7b06b8511d6dc2ff2f969385c831559205814be`
- License [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## APMonitor Temperature Control Lab

`tclab_two_heater.csv` derives from APMonitor's energy-balance regression example. It preserves time, both commanded heater percentages, and both recorded temperature channels. Headers were changed, unused set-point columns were removed, and fields were rounded to nine decimal places. The source supplies a laboratory heater experiment. Its estimated thermal rates do not describe the rack model.

- Source [APMonitor Temperature Control Lab regression data](https://github.com/APMonitor/arduino/blob/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression/Energy_balance_MIMO/Python_minimize/data.txt)
- SHA-256 `10278caee2b095cca028e19acd9146157a75cdd8426e0490231de7a9def8ebdc`
- License [Apache 2.0](LICENSE-APMonitor.txt)

## Rebuild the derived files

Run `python3 -m cooling.data_sources --output datasets` from the repository root. The importer checks both upstream files against their SHA-256 digests before writing either derived dataset.

## Arrival-only Azure windows

`azure_input_5s.csv` contains three disjoint UTC windows from the same conversational inference release. Only request context-token counts contribute to these bins. Requests are assigned in order to three logical racks within each window. The six-hour window starting 12 May at 00:00 supplies the chronological fit, selection, and first test partition. The two three-hour windows starting 14 May at 08:00 and 16 May at 10:00 remain outside fitting and tuning. The workload history resets at each window. No requests from the gaps are joined across windows.

The importer checks the release byte ranges against SHA-256 before reconstructing the windows. The 12 May range is listed above. The later windows use these ranges:

| UTC window | Inclusive source bytes | SHA-256 |
| --- | --- | --- |
| 14 May 08:00–11:00 | 350,000,000–383,554,431 | `1b9ef880bf7bc5f19c62ea9b21051b8c3a4467e5161ac36b983e9da4f8c541d5` |
| 16 May 10:00–13:00 | 750,000,000–783,554,431 | `030644c2a82c2144e781e6d77fc580437723447ff8ea1dda282b7f07ae381adc` |

## Additional thermal excitation

`tclab_random_steps.csv` is derived from APMonitor's separate randomized heater record. The original columns are re-labeled and rounded to nine decimal places. It is an additional training record. The test period in the original heater dataset is shared by the single-record and joint fits.

- Source [APMonitor second-order MIMO regression data](https://github.com/APMonitor/arduino/blob/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression/2nd_order_MIMO/GEKKO/data.txt)
- SHA-256 `60d009e96a592c3379cf2808cc06180ff517fd28b133eea9edf7038ce2d76b01`
- License [Apache 2.0](LICENSE-APMonitor.txt)
