//! A small visibility search. Every edge is authorized by the caller's capsule sweep.

use rendom_core::math::{Vec3, dot, sub};
use rendom_core::{Error, Name};
use std::collections::{BTreeMap, BTreeSet};

/// The body that stopped a sweep and its conservative world bounds.
#[derive(Clone, Debug)]
pub struct RouteBlock {
    pub thing: Name,
    pub place: Vec3,
    pub low: Vec3,
    pub high: Vec3,
}

#[derive(Debug)]
pub enum Route {
    Clear(Vec<Vec3>),
    Blocked(RouteBlock),
    Exhausted(RouteBlock),
    Limit { obstacles: usize },
}

/// Tries straight travel first. A blocked edge adds the obstacle's four corners, spaced
/// out by the capsule radius. Search at most twelve obstacles. An occupied
/// endpoint proves a block; exhausting the corner graph only ends the search.
pub fn route(
    from: Vec3,
    to: Vec3,
    radius: f32,
    mut sweep: impl FnMut(Vec3, Vec3) -> Result<Option<RouteBlock>, Error>,
) -> Result<Route, Error> {
    let Some(first) = sweep(from, to)? else {
        return Ok(Route::Clear(vec![from, to]));
    };
    for endpoint in [from, to] {
        if let Some(hit) = sweep(endpoint, endpoint)? {
            return Ok(Route::Blocked(hit));
        }
    }
    let mut points = vec![from, to];
    let mut obstacles = BTreeSet::new();
    let mut edges = BTreeMap::from([((0, 1), Some(first.clone()))]);
    let mut blocker = first.clone();
    let direction = sub(to, from);
    let extent = dot([direction[0], direction[1], 0.0], direction);
    let clearance = radius + 0.025;
    loop {
        if obstacles.len() == 12 {
            return Ok(Route::Limit {
                obstacles: obstacles.len(),
            });
        }
        obstacles.insert(blocker.thing);
        for x in [blocker.low[0] - clearance, blocker.high[0] + clearance] {
            for y in [blocker.low[1] - clearance, blocker.high[1] + clearance] {
                let along = if extent > 0.0 {
                    ((x - from[0]) * direction[0] + (y - from[1]) * direction[1]) / extent
                } else {
                    0.0
                };
                points.push([x, y, from[2] + direction[2] * along.clamp(0.0, 1.0)]);
            }
        }
        match shortest(&points, &obstacles, &mut edges, &mut sweep)? {
            Search::Path(path) => return Ok(Route::Clear(path)),
            Search::Blocked => return Ok(Route::Exhausted(first)),
            Search::Obstacle(hit) => blocker = hit,
        }
    }
}

enum Search {
    Path(Vec<Vec3>),
    Obstacle(RouteBlock),
    Blocked,
}

fn shortest(
    points: &[Vec3],
    obstacles: &BTreeSet<Name>,
    edges: &mut BTreeMap<(usize, usize), Option<RouteBlock>>,
    sweep: &mut impl FnMut(Vec3, Vec3) -> Result<Option<RouteBlock>, Error>,
) -> Result<Search, Error> {
    let mut next_obstacle = None;
    let mut distance = vec![f32::INFINITY; points.len()];
    let mut previous = vec![0; points.len()];
    let mut visited = vec![false; points.len()];
    distance[0] = 0.0;
    while let Some(at) = (0..points.len())
        .filter(|&i| !visited[i] && distance[i].is_finite())
        .min_by(|&a, &b| distance[a].total_cmp(&distance[b]))
    {
        if at == 1 {
            let mut path = vec![points[at]];
            let mut last = at;
            while last != 0 {
                last = previous[last];
                path.push(points[last]);
            }
            path.reverse();
            return Ok(Search::Path(path));
        }
        visited[at] = true;
        for next in (0..points.len()).filter(|&i| !visited[i]) {
            let travel = sub(points[next], points[at]);
            let cost = distance[at] + dot(travel, travel).sqrt();
            if cost >= distance[next] {
                continue;
            }
            let hit = match edges.entry((at, next)) {
                std::collections::btree_map::Entry::Occupied(edge) => edge.into_mut(),
                std::collections::btree_map::Entry::Vacant(edge) => {
                    edge.insert(sweep(points[at], points[next])?)
                }
            };
            if let Some(hit) = hit {
                if next_obstacle.is_none() && !obstacles.contains(&hit.thing) {
                    next_obstacle = Some(hit.clone());
                }
            } else {
                distance[next] = cost;
                previous[next] = at;
            }
        }
    }
    Ok(next_obstacle.map_or(Search::Blocked, Search::Obstacle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_limit_is_distinct_from_a_blocked_path() {
        let mut probes = 0;
        let found = route([0.0; 3], [3.0, 0.0, 0.0], 0.2, |from, to| {
            if from == to {
                return Ok(None);
            }
            probes += 1;
            Ok(Some(RouteBlock {
                thing: Name::new(&format!("wall_{probes}")).unwrap(),
                place: [1.0, 0.0, 0.0],
                low: [0.8, -0.5, 0.0],
                high: [1.2, 0.5, 1.0],
            }))
        })
        .unwrap();
        assert!(matches!(found, Route::Limit { obstacles: 12 }));
    }
}
