//! PUCT Monte-Carlo tree search with batched leaf evaluation (plan.md §10).
//!
//! The network runs in Python. [`Tree::select`] collects up to B leaves, adding a virtual loss
//! along each path so that one batch spreads over different lines; Python evaluates them;
//! [`Tree::expand`] adds the children with their priors and backs up the values.
//!
//! Values are expected scores in [-1, 1] (win - loss) plus a draw probability. Each node stores
//! its value sum `w` from the view of the player who made the move into it, so a parent picks the
//! child with the highest `w / n` plus the exploration term.
//!
//! Terminal positions are scored without the network: checkmate is -1 for the side to move;
//! stalemate, insufficient material, the 50-move rule and any repetition of an earlier position
//! of the game or the current line (twofold, as in Lc0) are draws.

use std::collections::VecDeque;

use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Move, Position, Role, uci::UciMove, zobrist::Zobrist64};

use crate::format::{CLOCK_UNKNOWN, EVAL_NONE, PlyRecord, encode_ply};

pub const HISTORY: usize = 8;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct SearchConfig {
    pub cpuct: f32,
    /// Unvisited children are valued at the parent's value minus this.
    pub fpu_reduction: f32,
    /// Softmax temperature applied to the policy logits when they become priors.
    pub policy_temperature: f32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self { cpuct: 1.75, fpu_reduction: 0.33, policy_temperature: 1.0 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Unexpanded,
    Pending,
    Expanded,
    Terminal,
}

#[derive(Clone, Debug)]
struct Node {
    parent: u32,
    mv: Option<Move>,
    prior: f32,
    n: u32,
    w: f32,
    d: f32,
    in_flight: u32,
    first_child: u32,
    n_children: u32,
    state: State,
    /// Value for the side to move in this position (Terminal only).
    terminal: f32,
}

impl Node {
    fn new(parent: u32, mv: Option<Move>, prior: f32) -> Self {
        Self {
            parent,
            mv,
            prior,
            n: 0,
            w: 0.0,
            d: 0.0,
            in_flight: 0,
            first_child: NONE,
            n_children: 0,
            state: State::Unexpanded,
            terminal: 0.0,
        }
    }
}

/// A position waiting for the network.
pub struct Leaf {
    node: u32,
    pub history: Vec<PlyRecord>,
    pub hist_len: usize,
    moves: Vec<Move>,
    pub actions: Vec<u16>,
}

/// Root statistics for one move.
pub struct MoveStats {
    pub mv: Move,
    pub visits: u32,
    pub q: f32,
    pub prior: f32,
}

pub struct Tree {
    cfg: SearchConfig,
    nodes: Vec<Node>,
    root_pos: Chess,
    /// Game positions up to and including the root, oldest first.
    game: Vec<Chess>,
    pending: Vec<Leaf>,
}

/// Policy index of a move (mirrors `features.move_to_action`): from * 64 + to in the side-to-move
/// view, under-promotions in 4096 + piece * 64 + from_file * 8 + to_file.
pub fn action_index(m: Move, turn: Color) -> u16 {
    let UciMove::Normal { from, to, promotion } = m.to_uci(CastlingMode::Standard) else {
        return 0;
    };
    let (mut f, mut t) = (from.to_u32() as u16, to.to_u32() as u16);
    if turn == Color::Black {
        f ^= 56;
        t ^= 56;
    }
    let under = match promotion {
        Some(Role::Knight) => Some(0),
        Some(Role::Bishop) => Some(1),
        Some(Role::Rook) => Some(2),
        _ => None,
    };
    match under {
        Some(piece) => 4096 + piece * 64 + (f % 8) * 8 + t % 8,
        None => f * 64 + t,
    }
}

pub fn parse_uci(pos: &Chess, text: &str) -> Result<Move, String> {
    let uci: UciMove = text.parse().map_err(|e| format!("{text}: {e}"))?;
    uci.to_move(pos).map_err(|e| format!("{text}: {e}"))
}

fn record(pos: &Chess) -> PlyRecord {
    encode_ply(pos, 0, CLOCK_UNKNOWN, EVAL_NONE)
}

fn hash(pos: &Chess) -> Zobrist64 {
    pos.zobrist_hash(EnPassantMode::Legal)
}

impl Tree {
    /// A tree for the position after `moves` from `start`. The root must not be game over.
    pub fn new(start: Chess, moves: &[Move], cfg: SearchConfig) -> Result<Self, String> {
        let mut game = vec![start];
        for &m in moves {
            let mut next = game.last().expect("non-empty").clone();
            next.play_unchecked(m);
            game.push(next);
        }
        let root_pos = game.last().expect("non-empty").clone();
        if root_pos.legal_moves().is_empty() {
            return Err("the game is over in the root position".into());
        }
        Ok(Self { cfg, nodes: vec![Node::new(NONE, None, 1.0)], root_pos, game, pending: Vec::new() })
    }

    pub fn root_position(&self) -> &Chess {
        &self.root_pos
    }

    /// Visits of the root (all completed playouts in the tree).
    pub fn visits(&self) -> u32 {
        self.nodes[0].n
    }

    pub fn n_pending(&self) -> usize {
        self.pending.len()
    }

    pub fn pending(&self) -> &[Leaf] {
        &self.pending
    }

    /// Root value for the side to move, and the draw probability.
    pub fn root_value(&self) -> (f32, f32) {
        let root = &self.nodes[0];
        if root.n == 0 {
            return (0.0, 0.0);
        }
        (-root.w / root.n as f32, root.d / root.n as f32)
    }

    fn children(&self, node: u32) -> std::ops::Range<u32> {
        let nd = &self.nodes[node as usize];
        if nd.first_child == NONE {
            return 0..0;
        }
        nd.first_child..nd.first_child + nd.n_children
    }

    fn best_child(&self, node: u32) -> u32 {
        let parent = &self.nodes[node as usize];
        let sqrt_n = ((parent.n + parent.in_flight) as f32).max(1.0).sqrt();
        let parent_q = if parent.n > 0 { -parent.w / parent.n as f32 } else { 0.0 };
        let fpu = parent_q - self.cfg.fpu_reduction;
        let mut best = (f32::NEG_INFINITY, NONE);
        for c in self.children(node) {
            let child = &self.nodes[c as usize];
            let visits = child.n + child.in_flight;
            let q = if visits == 0 { fpu } else { (child.w - child.in_flight as f32) / visits as f32 };
            let u = self.cfg.cpuct * child.prior * sqrt_n / (1 + visits) as f32;
            if q + u > best.0 {
                best = (q + u, c);
            }
        }
        best.1
    }

    /// Value for the side to move if `pos` ends the game; `line` holds the positions from the
    /// root's child down to `pos`'s parent.
    fn terminal_value(&self, pos: &Chess, legal: &[Move], line: &[Chess]) -> Option<f32> {
        if legal.is_empty() {
            return Some(if pos.is_check() { -1.0 } else { 0.0 });
        }
        if pos.is_insufficient_material() || pos.halfmoves() >= 100 {
            return Some(0.0);
        }
        let h = hash(pos);
        let window = pos.halfmoves() as usize;
        let earlier = line.iter().rev().chain(self.game.iter().rev());
        if earlier.take(window).any(|p| hash(p) == h) {
            return Some(0.0);
        }
        None
    }

    fn backup(&mut self, leaf: u32, value_stm: f32, draw: f32, remove_virtual_loss: bool) {
        let mut node = leaf;
        let mut v = -value_stm; // view of the player who moved into `leaf`
        loop {
            let nd = &mut self.nodes[node as usize];
            nd.n += 1;
            nd.w += v;
            nd.d += draw;
            if remove_virtual_loss {
                nd.in_flight -= 1;
            }
            if nd.parent == NONE {
                break;
            }
            node = nd.parent;
            v = -v;
        }
    }

    fn history(&self, line: &[Chess]) -> (Vec<PlyRecord>, usize) {
        let positions = line.iter().rev().chain(self.game.iter().rev()).take(HISTORY);
        let mut out: Vec<PlyRecord> = positions.map(record).collect();
        let n = out.len();
        let earliest = out[n - 1];
        out.resize(HISTORY, earliest);
        (out, n)
    }

    /// One descent. Returns true if it produced a new pending leaf, false if it ended in a
    /// terminal node (already backed up) or ran into a leaf that is already pending.
    fn descend(&mut self) -> (bool, bool) {
        let mut node = 0u32;
        let mut line: Vec<Chess> = Vec::new();
        loop {
            match self.nodes[node as usize].state {
                State::Terminal => {
                    let v = self.nodes[node as usize].terminal;
                    self.backup(node, v, if v == 0.0 { 1.0 } else { 0.0 }, false);
                    return (false, false);
                }
                State::Pending => return (false, true),
                State::Expanded => {
                    let child = self.best_child(node);
                    let mv = self.nodes[child as usize].mv.expect("child has a move");
                    let mut next = line.last().unwrap_or(&self.root_pos).clone();
                    next.play_unchecked(mv);
                    line.push(next);
                    node = child;
                }
                State::Unexpanded => {
                    let pos = line.last().unwrap_or(&self.root_pos).clone();
                    let legal: Vec<Move> = pos.legal_moves().into_iter().collect();
                    let before = &line[..line.len().saturating_sub(1)];
                    if node != 0
                        && let Some(v) = self.terminal_value(&pos, &legal, before)
                    {
                        let nd = &mut self.nodes[node as usize];
                        nd.state = State::Terminal;
                        nd.terminal = v;
                        self.backup(node, v, if v == 0.0 { 1.0 } else { 0.0 }, false);
                        return (false, false);
                    }
                    self.nodes[node as usize].state = State::Pending;
                    let mut i = node;
                    while i != NONE {
                        self.nodes[i as usize].in_flight += 1;
                        i = self.nodes[i as usize].parent;
                    }
                    let (history, hist_len) = self.history(&line);
                    let turn = pos.turn();
                    let actions = legal.iter().map(|&m| action_index(m, turn)).collect();
                    self.pending.push(Leaf { node, history, hist_len, moves: legal, actions });
                    return (true, false);
                }
            }
        }
    }

    /// Collects up to `max_leaves` positions for the network; terminal positions met on the way
    /// are scored directly. Stops early when a descent runs into a pending leaf.
    pub fn select(&mut self, max_leaves: usize) -> usize {
        let attempts = 2 * max_leaves + 8;
        for _ in 0..attempts {
            if self.pending.len() >= max_leaves {
                break;
            }
            let (_, collision) = self.descend();
            if collision {
                break;
            }
        }
        self.pending.len()
    }

    /// Network results for the pending leaves, in order: logits for each leaf's legal moves
    /// (concatenated), and value (W - L) and draw probability for each leaf's side to move.
    pub fn expand(&mut self, logits: &[f32], values: &[f32], draws: &[f32]) -> Result<(), String> {
        let total: usize = self.pending.iter().map(|l| l.moves.len()).sum();
        if logits.len() != total || values.len() != self.pending.len() || draws.len() != self.pending.len() {
            return Err(format!(
                "expand: expected {total} logits and {} values, got {} and {}",
                self.pending.len(),
                logits.len(),
                values.len()
            ));
        }
        let pending = std::mem::take(&mut self.pending);
        let mut offset = 0;
        for (i, leaf) in pending.into_iter().enumerate() {
            let k = leaf.moves.len();
            let scaled: Vec<f32> =
                logits[offset..offset + k].iter().map(|&x| x / self.cfg.policy_temperature).collect();
            offset += k;
            let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = scaled.iter().map(|&x| (x - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let first = self.nodes.len() as u32;
            for (m, e) in leaf.moves.iter().zip(&exp) {
                self.nodes.push(Node::new(leaf.node, Some(*m), e / sum));
            }
            let nd = &mut self.nodes[leaf.node as usize];
            nd.first_child = first;
            nd.n_children = k as u32;
            nd.state = State::Expanded;
            self.backup(leaf.node, values[i], draws[i], true);
        }
        Ok(())
    }

    pub fn root_stats(&self) -> Vec<MoveStats> {
        self.children(0)
            .map(|c| {
                let nd = &self.nodes[c as usize];
                let q = if nd.n > 0 { nd.w / nd.n as f32 } else { f32::NAN };
                MoveStats { mv: nd.mv.expect("child has a move"), visits: nd.n, q, prior: nd.prior }
            })
            .collect()
    }

    fn most_visited(&self, node: u32) -> Option<u32> {
        let key = |c: &u32| {
            let nd = &self.nodes[*c as usize];
            (nd.n, if nd.n > 0 { nd.w / nd.n as f32 } else { f32::NEG_INFINITY }, nd.prior)
        };
        self.children(node).max_by(|a, b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal))
    }

    pub fn best_move(&self) -> Option<Move> {
        self.most_visited(0).map(|c| self.nodes[c as usize].mv.expect("child has a move"))
    }

    /// Principal variation: most-visited children from the root.
    pub fn pv(&self, max_len: usize) -> Vec<Move> {
        let mut out = Vec::new();
        let mut node = 0;
        while out.len() < max_len {
            match self.most_visited(node) {
                Some(c) if self.nodes[c as usize].n > 0 => {
                    out.push(self.nodes[c as usize].mv.expect("child has a move"));
                    node = c;
                }
                _ => break,
            }
        }
        out
    }

    /// Moves the root to the position after `mv`, keeping that subtree. Returns whether a searched
    /// subtree was reused. Pending leaves are dropped.
    pub fn advance(&mut self, mv: Move) -> Result<bool, String> {
        if !self.root_pos.is_legal(mv) {
            return Err(format!("illegal move {mv} in the root position"));
        }
        self.pending.clear();
        for nd in &mut self.nodes {
            nd.in_flight = 0;
            if nd.state == State::Pending {
                nd.state = State::Unexpanded;
            }
        }
        let mut next = self.root_pos.clone();
        next.play_unchecked(mv);
        if next.legal_moves().is_empty() {
            return Err("the game is over after this move".into());
        }
        let child = self.children(0).find(|&c| self.nodes[c as usize].mv == Some(mv));
        self.game.push(next.clone());
        self.root_pos = next;

        let Some(child) = child.filter(|&c| self.nodes[c as usize].state == State::Expanded) else {
            self.nodes = vec![Node::new(NONE, None, 1.0)];
            return Ok(false);
        };
        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut root = self.nodes[child as usize].clone();
        root.parent = NONE;
        root.mv = None;
        nodes.push(root);
        let mut queue = VecDeque::from([(child, 0u32)]);
        while let Some((old, new)) = queue.pop_front() {
            let range = self.children(old);
            if range.is_empty() || self.nodes[old as usize].state != State::Expanded {
                nodes[new as usize].first_child = NONE;
                nodes[new as usize].n_children = 0;
                continue;
            }
            let start = nodes.len() as u32;
            nodes[new as usize].first_child = start;
            for (k, c) in range.enumerate() {
                let mut copy = self.nodes[c as usize].clone();
                copy.parent = new;
                nodes.push(copy);
                queue.push_back((c, start + k as u32));
            }
        }
        self.nodes = nodes;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;

    fn pos(fen: &str) -> Chess {
        Fen::from_ascii(fen.as_bytes()).unwrap().into_position(CastlingMode::Standard).unwrap()
    }

    /// Uniform priors, value 0, draw 0: search guided only by terminal positions.
    fn run(tree: &mut Tree, playouts: u32) {
        while tree.visits() < playouts {
            tree.select(8);
            let n: usize = tree.pending().iter().map(|l| l.actions.len()).sum();
            let k = tree.n_pending();
            tree.expand(&vec![0.0; n], &vec![0.0; k], &vec![0.0; k]).unwrap();
        }
    }

    #[test]
    fn finds_mate_in_one() {
        let mut tree = Tree::new(pos("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"), &[], SearchConfig::default())
            .unwrap();
        run(&mut tree, 400);
        assert_eq!(tree.best_move().unwrap().to_uci(CastlingMode::Standard).to_string(), "a1a8");
        assert!(tree.root_value().0 > 0.5);
    }

    #[test]
    fn visits_add_up_and_virtual_loss_clears() {
        let mut tree = Tree::new(Chess::default(), &[], SearchConfig::default()).unwrap();
        run(&mut tree, 300);
        let child_visits: u32 = tree.root_stats().iter().map(|s| s.visits).sum();
        assert_eq!(child_visits + 1, tree.visits()); // the root's own first evaluation
        assert!(tree.nodes.iter().all(|n| n.in_flight == 0));
        let prior_sum: f32 = tree.root_stats().iter().map(|s| s.prior).sum();
        assert!((prior_sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn batch_spreads_over_moves() {
        let mut tree = Tree::new(Chess::default(), &[], SearchConfig::default()).unwrap();
        run(&mut tree, 1); // expand the root
        assert_eq!(tree.select(16), 16);
        let distinct: std::collections::HashSet<u32> = tree.pending().iter().map(|l| l.node).collect();
        assert_eq!(distinct.len(), 16);
    }

    #[test]
    fn repetition_and_stalemate_are_draws() {
        // Knight shuffle: after Nf3 Nf6 Ng1 Ng8 the start position repeats.
        let start = Chess::default();
        let mut p = start.clone();
        let mut moves = Vec::new();
        for uci in ["g1f3", "g8f6", "f3g1"] {
            let m = parse_uci(&p, uci).unwrap();
            p.play_unchecked(m);
            moves.push(m);
        }
        let tree = Tree::new(start, &moves, SearchConfig::default()).unwrap();
        let back = parse_uci(tree.root_position(), "f6g8").unwrap();
        let mut after = tree.root_position().clone();
        after.play_unchecked(back);
        let legal: Vec<Move> = after.legal_moves().into_iter().collect();
        assert_eq!(tree.terminal_value(&after, &legal, &[]), Some(0.0));

        let stalemate = pos("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
        assert_eq!(tree.terminal_value(&stalemate, &[], &[]), Some(0.0));
        let mated = pos("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
        assert_eq!(tree.terminal_value(&mated, &[], &[]), Some(-1.0));
    }

    #[test]
    fn advance_keeps_the_subtree() {
        let mut tree = Tree::new(Chess::default(), &[], SearchConfig::default()).unwrap();
        run(&mut tree, 500);
        let best = tree.best_move().unwrap();
        let best_visits = tree.root_stats().iter().find(|s| s.mv == best).unwrap().visits;
        assert!(tree.advance(best).unwrap());
        assert_eq!(tree.visits(), best_visits);
        let child_visits: u32 = tree.root_stats().iter().map(|s| s.visits).sum();
        assert_eq!(child_visits + 1, tree.visits());
        run(&mut tree, best_visits + 50); // keeps searching from the new root
        let unseen = tree.root_stats().iter().find(|s| s.visits == 0).map(|s| s.mv);
        if let Some(m) = unseen {
            assert!(!tree.advance(m).unwrap()); // nothing to reuse: fresh root
            assert_eq!(tree.visits(), 0);
        }
    }

    #[test]
    fn action_index_flips_for_black() {
        let p = pos("4k3/8/8/8/8/8/8/4K3 b - - 0 1");
        let m = parse_uci(&p, "e8d8").unwrap();
        // e8 -> e1 (4), d8 -> d1 (3) in Black's mirrored view.
        assert_eq!(action_index(m, Color::Black), 4 * 64 + 3);
        let promo = pos("8/1P6/8/8/8/8/8/k6K w - - 0 1");
        let under = parse_uci(&promo, "b7b8r").unwrap();
        assert_eq!(action_index(under, Color::White), 4096 + 2 * 64 + 8 + 1);
        let queen = parse_uci(&promo, "b7b8q").unwrap();
        assert_eq!(action_index(queen, Color::White), 49 * 64 + 57);
    }
}
