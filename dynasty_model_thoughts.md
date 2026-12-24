**College -> Dynasty Production Evaluation**

- We want to evaluate two things: **immediate production** and **long-term prospect value** (thinking in terms of 3ish year return)
- Model should be flexible to include pre-draft and post-draft
  - Predraft should include hs prestige and college production (adjusted for opponent/team situation)
  - Postdraft should account for draft capital and NFL team situation (especially playstyle and competition at position)

I want a rolling sort of model that builds by draft class.
- So for 2027 draft class guys, it takes into account all of their college years of production, as well as their HS prestige, and compares it to prior draft picks and their success
- going backwards, for 2028 guys take their years of production and compare it to the first n years of production for other draft guys. So if a player has played their freshman and sophomore years, we should train on just freshman/sophomore/hs data for prior draft players to get a current prospect grade
- This should carry back so we have a prospect grade for every player who has played in college, trained on comparing the NFL success of players with similar profiles at this point of their career (using machine learning)

