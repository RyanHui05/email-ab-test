# Email campaign test: recommendation (one page)

**Decision:** Send the promotional email, use the **men's version** for everyone, and do not build a personalised targeting model from this data.

## What we tested
64,000 recent customers were split at random into three equal groups: one got an email featuring men's products, one got an email featuring women's products, and one got no email. We tracked who visited the website, who bought, and how much they spent over the next two weeks.

## What happened
| | No email | Men's email | Women's email |
|---|---|---|---|
| Customers | 21,306 | 21,307 | 21,387 |
| Bought something | 0.57% | **1.25%** | 0.88% |
| Average spend per customer | $0.65 | **$1.42** | $1.08 |

- **Both emails worked.** The men's email roughly doubled the purchase rate (+0.68 extra buyers per 100 customers; plausible range +0.50 to +0.86). The women's email added +0.31 per 100 (range +0.15 to +0.47). Results this large are very unlikely to be chance.
- **The men's email beat the women's email**, by 0.37 extra buyers per 100 (range +0.17 to +0.57) and $0.35 more spend per customer (range $0.03 to $0.66).
- **The extra money comes from more people buying, not bigger orders.** Order sizes among buyers were similar in all three groups.
- **The groups were properly randomised.** Group sizes and customer profiles matched almost exactly.

## Is it worth the cost?
The men's email added about **$0.77 of sales per customer emailed** (range $0.49 to $1.05). Sales are not profit. At a 40% margin that is about $0.31 of profit per email, so the campaign pays off when the total cost of sending one email (including any discount offered) is below that. Our data has no cost information; finance should confirm the real figure.

## Why not target customers individually?
We built machine-learning models to predict who responds to which email and tested the resulting targeting plan on the experiment itself. It did **not** beat simply sending everyone the men's email. Purchases are too rare (about 1 in 100) to learn reliable individual differences. One pattern is worth a follow-up test: the women's email drew noticeably more website **visits** from customers who had bought women's products before.

## For the next test
- To detect a smaller improvement (for example +20% more buyers) we would need about **75,000 customers per group**.
- If the team wants to check results while a test is running, use a **sequential test** designed for it. Checking an ordinary test daily and stopping at the first good result produced false "wins" in **25% of simulated no-effect tests** (20 checks), instead of the intended 5%. With a sequential test, this campaign could likely have been called after about a fifth of the customers.

*Limits: one two-week test from 2008 on existing customers; no data on unsubscribes, long-term effects or costs.*
