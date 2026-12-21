# Launch tracking plan: SC-009 and SC-010

Two numbers from the spec. Both are first-guess targets, not figures from data, so the point of
this plan is to measure them honestly and report what we find, including if we miss.

- **SC-009:** at least 500 GitHub stars within 30 days of launch.
- **SC-010:** at least 5% of repository visitors click through to fortitude-omnis.group or another
  Fortitude product, measured with tagged links.

Launch day is "day 0". It is the day the repository is made public and the first announcement is
posted. Both of those need the owner's yes first (Constitution X), so nothing below starts until
then.

## SC-009: stars

**Source:** the GitHub API, which keeps the star count and, with `Accept:
application/vnd.github.star+json`, the time of every star.

- Record the count once a day for 30 days, at the same time, in `docs/launch/tracking/stars.csv`
  with the columns `date,stars,forks,watchers,open_issues`.
- Day 0 reading is taken before the first announcement goes out, so growth is measured from the
  real starting point.
- Pull the starring timestamps (`GET /repos/Fortitude-Group/OmnisLens/stargazers`, paged) at day 1,
  7 and 30 so the daily curve can be rebuilt after the fact if a day is missed.
- Success is `stars >= 500` on day 30. Report the actual number whichever side of 500 it lands.
- Write down every announcement with its date and time (see the log below). A jump on a day with
  no post is worth explaining, and a post that moved nothing is worth knowing.

## SC-010: click-through to Fortitude

The question is what share of repository visitors follow a link to fortitude-omnis.group or
another Fortitude product. We have two halves: the visitors, and the clicks.

**Visitors (denominator):** GitHub repository traffic (Insights, Traffic, or
`GET /repos/Fortitude-Group/OmnisLens/traffic/views`). It reports unique visitors and views per
day, but only for the last 14 days, so it must be saved every week at the latest. Do it daily
alongside the star count, into `docs/launch/tracking/traffic.csv` with `date,views,unique_visitors`
and `date,clones,unique_cloners`. Use unique visitors as the denominator.

**Clicks (numerator):** every link from the repo (README, footer, docs, the visualiser footer, the
LM Studio plugin page and release notes) to a Fortitude property carries UTM parameters:

```
https://fortitude-omnis.group/?utm_source=github&utm_medium=repo&utm_campaign=omnislens-launch&utm_content=<placement>
```

`utm_content` says where the link was: `readme-header`, `readme-footer`, `visualiser-footer`,
`release-notes`, `docs-<page>`, `lmstudio-plugin`. For a second Fortitude product, the same
parameters with that product's own URL. The same rule applies to links we post on other sites, with
`utm_source` set to the site (`devto`, `x`, `bluesky`, `reddit`, `hn`, `substack`) and
`utm_medium` to `post`, so we can tell the repo's own traffic from the rest.

Counting the clicks happens on the Fortitude side, in whatever web analytics those sites already
run (Cloudflare Web Analytics, or the site's own). Filter sessions where `utm_source=github` and
`utm_campaign=omnislens-launch`, and count by `utm_content`. Save a weekly export in
`docs/launch/tracking/clicks.csv`.

**The rate:** `clicks (utm_source=github) / unique repo visitors`, over the 30 days. Success is 5%
or more.

### Known limits (say so in the write-up)

- GitHub's visitor count and the analytics' session count are different instruments. Browsers that
  block analytics, or that strip query strings, undercount clicks. Treat the figure as a floor.
- Unique visitors over 30 days cannot be summed from daily uniques without double counting returning
  people. Use the sum of daily uniques as the denominator and say it is that, which makes the rate
  lower (more conservative) than the true one.
- Links that are not tagged (someone copies the bare URL from the README) are not counted. Check
  before launch that none of ours are bare.
- Bots and crawlers show up in both numbers.

## Pre-launch checks

- [ ] Every outbound Fortitude link in the repo has the UTM block (grep for `fortitude-omnis.group`
      and for each product URL, and confirm each one has `utm_source=github`).
- [ ] The visualiser footer links (FR-026) carry `utm_content=visualiser-footer`.
- [ ] The Fortitude site analytics can filter by `utm_campaign` (try one test visit).
- [ ] `docs/launch/tracking/` exists with empty CSVs and the header rows.
- [ ] A day 0 star, traffic and clone reading is saved before the first post.

## Announcement log

One row per post, so the star curve can be read against it.

| Date and time (UTC) | Channel | Link used (with UTM) | Notes |
|---------------------|---------|----------------------|-------|
|                     |         |                      |       |

## Report

On day 30 write `docs/launch/results.md`: stars against 500, click-through against 5%, the daily
curve, which posts moved it, and the limits above. If a target is missed, say by how much and what
we think the cause was. The spec calls both numbers first guesses, so a miss is information.
