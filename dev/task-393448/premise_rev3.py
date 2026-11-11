"""One-off: premise table revision 2 -> 3 (dev helper)."""
import shutil
from pathlib import Path

d = Path(__file__).parent
p = d / "premise_table.txt"
shutil.copy(p, d / "superseded" / "premise_table_rev2.txt")
s = p.read_text(encoding="utf-8")


def R(a, b):
    global s
    assert a in s, a[:90]
    s = s.replace(a, b, 1)


R("#393448 hawk-alarm-silence: physical premise table, revision 2 (2026-11-10).",
  "#393448 hawk-alarm-silence: physical premise table, revision 3 (2026-11-10).\n"
  "Revision 2 (superseded/premise_table_rev2.txt) FAILED the strict review on: (1) freeze deficit 2.3-3.0 min vs the\n"
  "cited 4.8-min mean; (2) mu 0.20-0.45 left 64-82 % of encounters unrelayed; (3) a goldcrest-like example the marks\n"
  "do not match. Changes in the generator: freeze deficits 253-291 s (4.2-4.9 min); hawk-alarm events 2.5-3.7 per\n"
  "daylight hour (about the same total silenced time); mu 0.60-0.75 (2.3-4.1 seet calls per event); examples renamed;\n"
  "the responses evoked by a seet call follow its latent caller, not the detector's label; the unused seet sd removed.\n"
  "The minor points of the review are worded below.")
R("A resident mixed-species winter flock (for example a tit, a long-tailed-tit-like and a goldcrest-\nlike species) forages through the wood.",
  "A resident mixed-species winter flock of three tit-like species forages through the wood.")
R("Accipiters hunting in the wood are met several times an hour;\neach encounter starts with a seet call that other birds relay, and the whole flock freezes for minutes.",
  "Hawk-alarm events (sightings of accipiters and other raptors, many of them false alarms) occur a few\n"
  "times an hour; each starts with a seet call that other birds relay, and the whole flock freezes for minutes.")
R("nothing at all is recorded outside civil twilight (0 calls); 4.9-6.8 % of calls in civil twilight",
  "nothing at all is recorded outside civil twilight (0 calls); 4.8-6.8 % of calls in civil twilight; the activity "
  "window steps from 0 to about 0.13 of its daytime value at civil dawn and back at civil dusk (stated idealisation: "
  "activity starts and stops with civil twilight)")
R("330-553 (24,444-36,877 calls per 24-day dataset); daylight mean 0.66-1.09 calls/min per label; busiest 10 min 4.2-9.5 calls/min per label",
  "326-548 (24,340-36,593 calls per 24-day dataset); daylight mean 0.64-1.07 calls/min per label; busiest 10 min 4.2-10.7 calls/min per label")
R("| tit playback studies (morning peak); Ekman 1989", "| model assumption (no numeric source)")
R("flock level M(t) (presence near the recorder and vocal activity; shared by the three species)",
  "flock level M(t) (the flock's presence near the recorder; shared by the three species)")
R("| mixed flocks move through their winter range as one unit and stay near a point for tens of minutes | Ekman 1989; Gaddis 1980",
  "| mixed flocks move through their winter range as one unit; a residence of tens of minutes near one point is the model's assumption | Ekman 1989; Gaddis 1980")
R("realised response shares 0.17-0.50 |",
  "realised response shares 0.17-0.52; 1.3-3.0 % of the response mass lies beyond 300 s, where the flock may have moved "
  "(responses are not scaled by M: stated idealisation); responses evoked by seet calls (inside the freeze they start) "
  "are 0.10-0.47 % of all calls (evidence/premise_extra.txt) |")
R("hawk encounters | Poisson, rate r x M(t) x daylight window: 4.1-5.8 per daylight hour at the mean flock level (780-1,103 per dataset); none in the dark | accipiters hunt flocks repeatedly during the short winter day; hawk alarms in winter flocks are frequent and many are given to non-dangerous birds (false alarms)",
  "hawk-alarm events | Poisson, rate r x M(t) x daylight window: 2.5-3.7 per daylight hour (482-706 per dataset); none in the dark | hawk alarms in winter flocks are frequent and many are given to non-dangerous birds (false alarms)")
R("seet calls per encounter (relays) | the first seet call is relayed by Poisson(mu) seet calls 0.2-3 s later, each relayed in turn (mu 0.20-0.45): 1.24-1.82 seet calls per encounter; 20-46 % of seet calls within 3 s of the previous one",
  "seet calls per event (relays) | the first seet call is relayed by Poisson(mu) seet calls 0.2-3 s later, each relayed in turn (mu 0.60-0.75): 2.3-4.1 seet calls per event (P(no relay) 0.47-0.55); 58-76 % of seet calls within 3 s of the previous one; 1,178-2,761 seet calls per dataset")
R("the detector's species label of a seet call is drawn from fixed probabilities (it does not identify the caller): the share of seet calls is scored over all calls, not per species",
  "the detector's species label of a seet call is drawn from fixed probabilities independently of its latent caller: the share of seet calls is scored over all calls, not per species; responses to a seet call follow its caller")
R("uniform over a 1.8-kHz range centred near 7.8-8.2 kHz, blurred by 0.15 kHz), on [6.8, 9.2] kHz | seet calls are high-frequency pure tones of about 7-8 kHz (6-12 kHz in some species)",
  "uniform over a 1.8-kHz range centred at 7.7-8.1 kHz, blurred by 0.15 kHz), on [6.8, 9.2] kHz | seet calls are high-frequency pure tones of about 7-8 kHz; at 8 kHz the tit hears far better than the hawk")
R("1,103-4,243 regular calls per dataset inside 6.8-9.0 kHz, where seet calls are 10-22 % of calls",
  "1,091-4,130 regular calls per dataset inside 6.8-9.0 kHz, where seet calls are 12-29 % of calls")
R("high thin 'see' calls of tits, long-tailed tits and goldcrests at about 7-9 kHz overlap the seet band",
  "high thin 'see' calls of tits at about 7-9 kHz overlap the seet band")
a = s.index("freeze after a seet call |")
b = s.index("\n", a)
s = s[:a] + ("freeze after a seet call | Phi(t) = psi(time since the latest seet call); psi(0+) 0.05-0.18 (near silence), "
             "psi <= 0.25 at 30 s, half recovered after 237-321 s, deficit 253-291 s (4.2-4.9 min of full-silence "
             "equivalent), psi(600 s) 0.875-1, psi = 1 from 900 s; resets at each new seet call; applies to spontaneous "
             "calls and responses of all species, not to seet calls; daylight mean Phi 0.79-0.86, Phi < 0.5 on 12-23 % "
             "of daylight | after alarm calls, parids, nuthatches and woodpeckers freeze for up to 15 min (mean 4.8 min, "
             "SD 3.2, n = 49); the model's deficit is 88-101 % of that mean; one curve after every seet call (the spread "
             "of real freezes, SD 3.2 min, is not modelled: stated idealisation) | Gaddis 1980, as reported in Condor "
             "89(4): 936-940") + s[b:]
R("| 0.14-0.43 % of consecutive same-label gaps (different birds)", "| 0.19-0.55 % of consecutive same-label gaps (different birds)")
p.write_text(s, encoding="utf-8", newline="\n")
print("revision 3 written")
