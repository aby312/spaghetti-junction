# Barriers: every edge has one, or a reason why not

`python src/edges_check.py` goes along both sides of every motorway, ramp and bridge, every 2 m, and says what stands beside the lane. `close_edges()` in `src/build.py` runs the same test while building and puts a barrier where nothing stands: in the middle between opposite carriageways, just past the seal elsewhere.

Reasons for no barrier:

- **Joins:** the lanes beside it run the same way at the same height, because two roads merge or part. Painted lines only, as in the films.
- **Junction:** a city street or a crossing road meets the ramp there.
- **Inside:** the made-up paved ground of the Grafton loop.
- **Ends of the map, Onewa Road and a few bridge ends:** the two directions run into one another within some metres, or the computer drivers' line passes there.

City streets have kerbs. They get a barrier only on bridges, beside drops and under overpasses. The Harbour Bridge has a movable concrete barrier between the two directions of its four middle lanes. It is left out on purpose (Tony, 2 January 2027), and so are the road works that stood there that day. All four middle lanes run north, as in OpenStreetMap.

The real centre barrier on SH1 and SH16 is concrete, about 0.9 m high (docs/films.md). Ours is the same shape, 0.95 m.
