# Contributing

GDX is new. The most useful help right now is results from other GPUs and clear bug reports. Also in the future we plan to make other MoE models usable on tight hardware constraints.

## Share a speed result

1. Close games, browsers and other GPU programs.
2. Run `gdx bench --share` (`.\gdx` on Windows, `./gdx` on Linux). It takes about 2-3 minutes.
3. Open a [Benchmark result issue](https://github.com/nathanpi8/gdx/issues/new?template=benchmark-result.yml) and paste the block it prints.

The block has no host name, user name, paths or IP address. Nothing is uploaded by GDX: you decide what to post.
We copy results into [docs/RESULTS.md](docs/RESULTS.md) by hand. The numbers are posted by users and not checked by the project.

Results from Linux, from laptops, from RTX 20 / 40 / 50 cards and from GPUs with 12 GB or more are especially welcome.

## Report a bug

Open a [Bug report](https://github.com/nathanpi8/gdx/issues/new?template=bug-report.yml) with:

- what you ran, what you expected and what happened,
- the output of `gdx check`,
- the last lines of the error output (for a bench: `bench/server_<label>.log`).

Remove your user name from paths before you paste. Read [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) first: many problems are VRAM held by other programs.

## Pull requests

Small, focused pull requests are easiest to review. For speed changes, include `gdx bench` numbers from before and after,
in the same session on the same PC. For changes that can change output, say how you checked quality.

By contributing you agree that your contribution is licensed under Apache-2.0, the license of this repository.
