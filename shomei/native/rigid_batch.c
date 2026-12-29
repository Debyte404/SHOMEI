#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#define SHOMEI_EXPORT __declspec(dllexport)
#else
#define SHOMEI_EXPORT
#endif

typedef struct {
    double v[3];
} Vec3;

typedef struct {
    Vec3 x, y, normal;
    double length, along, height;
} TriangleFrame;

static Vec3 sub(Vec3 a, Vec3 b)
{
    return (Vec3){{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2]}};
}

static Vec3 scale(Vec3 a, double s)
{
    return (Vec3){{s * a.v[0], s * a.v[1], s * a.v[2]}};
}

static double dot(Vec3 a, Vec3 b)
{
    return a.v[0] * b.v[0] + a.v[1] * b.v[1] + a.v[2] * b.v[2];
}

static Vec3 cross(Vec3 a, Vec3 b)
{
    return (Vec3){{
        a.v[1] * b.v[2] - a.v[2] * b.v[1],
        a.v[2] * b.v[0] - a.v[0] * b.v[2],
        a.v[0] * b.v[1] - a.v[1] * b.v[0],
    }};
}

static Vec3 point(const double *xyz, int i)
{
    const double *p = xyz + 3 * i;
    return (Vec3){{p[0], p[1], p[2]}};
}

static int triangle_frame(Vec3 a, Vec3 b, Vec3 c, TriangleFrame *frame)
{
    Vec3 edge = sub(b, a);
    Vec3 third = sub(c, a);
    frame->length = sqrt(dot(edge, edge));
    if (!(frame->length > 0.0)) {
        return 0;
    }

    frame->x = scale(edge, 1.0 / frame->length);
    Vec3 normal = cross(frame->x, third);
    frame->height = sqrt(dot(normal, normal));
    if (!(frame->height > 0.0)) {
        return 0;
    }

    frame->normal = scale(normal, 1.0 / frame->height);
    frame->y = cross(frame->normal, frame->x);
    frame->along = dot(frame->x, third);
    return 1;
}

static int fit_triangle(const double *source, const double *target,
                        const int32_t ids[3], double pose[12])
{
    Vec3 p0 = point(source, ids[0]), p1 = point(source, ids[1]), p2 = point(source, ids[2]);
    Vec3 q0 = point(target, ids[0]), q1 = point(target, ids[1]), q2 = point(target, ids[2]);
    TriangleFrame p, q;
    if (!triangle_frame(p0, p1, p2, &p) || !triangle_frame(q0, q1, q2, &q)) {
        return 0;
    }

    /*
     * In either right-handed frame the triangle coordinates are
     * (0,0), (length,0), (along,height). The centered covariance is
     * two-dimensional. Its proper polar rotation needs only its trace
     * and skew, with the frame normals mapped to each other.
     */
    double mp = (p.length + p.along) / 3.0;
    double mq = (q.length + q.along) / 3.0;
    double c00 = p.length * q.length + p.along * q.along - 3.0 * mp * mq;
    double c01 = (q.along - mq) * p.height;
    double c10 = (p.along - mp) * q.height;
    double c11 = 2.0 * p.height * q.height / 3.0;
    double determinant = p.length * p.height * q.length * q.height / 3.0;
    double total = c00 * c00 + c01 * c01 + c10 * c10 + c11 * c11;
    double discriminant = fmax(0.0, total * total - 4.0 * determinant * determinant);
    double s0 = sqrt(0.5 * (total + sqrt(discriminant)));
    if (!isfinite(s0) || !(s0 > 0.0) || !(determinant / s0 > fmax(1e-12, 1e-6 * s0))) {
        return 0;
    }

    double cosine = c00 + c11, sine = c10 - c01;
    double norm = sqrt(cosine * cosine + sine * sine);
    cosine /= norm;
    sine /= norm;
    Vec3 center_p, center_q;
    for (int j = 0; j < 3; ++j) {
        center_p.v[j] = (p0.v[j] + p1.v[j] + p2.v[j]) / 3.0;
        center_q.v[j] = (q0.v[j] + q1.v[j] + q2.v[j]) / 3.0;
    }

    for (int i = 0; i < 3; ++i) {
        double x = cosine * q.x.v[i] + sine * q.y.v[i];
        double y = -sine * q.x.v[i] + cosine * q.y.v[i];
        for (int j = 0; j < 3; ++j) {
            pose[3 * i + j] = x * p.x.v[j] + y * p.y.v[j] + q.normal.v[i] * p.normal.v[j];
        }
        pose[9 + i] = center_q.v[i] - (
            pose[3 * i] * center_p.v[0] + pose[3 * i + 1] * center_p.v[1]
            + pose[3 * i + 2] * center_p.v[2]
        );
    }
    return 1;
}

SHOMEI_EXPORT int shomei_batch_abi_version(void)
{
    return 9;
}

enum RankMode {
    RANK_COUNT = 0,
    RANK_SOFT = 1,
    RANK_MSAC = 2,
    RANK_GROUPS = 3,
};

static double squared_residual(const double *p, const double *q, const double pose[12])
{
    double x = pose[0] * p[0] + pose[1] * p[1] + pose[2] * p[2] + pose[9] - q[0];
    double y = pose[3] * p[0] + pose[4] * p[1] + pose[5] * p[2] + pose[10] - q[1];
    double z = pose[6] * p[0] + pose[7] * p[1] + pose[8] * p[2] + pose[11] - q[2];
    return x * x + y * y + z * z;
}

static double evidence_score(const double *source, const double *primary, const double *other,
                             int point_count, int choices, const double pose[12], double cutoff, int step)
{
    double score = 0.0;
    for (int i = 0; i < point_count; i += step) {
        const double *p = source + 3 * i;
        double best = cutoff;
        int inlier = 0;
        for (int j = 0; j < choices; ++j) {
            double squared = squared_residual(p, other + 3 * (i * choices + j), pose);
            if (squared <= best) {
                best = squared;
                inlier = 1;
            }
        }
        if (inlier) {
            double previous = primary ? squared_residual(p, primary + 3 * i, pose) : INFINITY;
            score += previous <= cutoff ? fmax(0.0, (previous - best) / cutoff) : 2.0 - best / cutoff;
        }
    }
    return score;
}

SHOMEI_EXPORT double shomei_evidence_score(const double *source, const double *primary, const double *other,
                                         int point_count, int choices, const double pose[12], double cutoff)
{
    return evidence_score(source, primary, other, point_count, choices, pose, cutoff, 1);
}

SHOMEI_EXPORT int shomei_reassign_inliers(
    const double *source, const double *primary, const double *other, int point_count, int choices,
    const double pose[12], double cutoff, double *assigned, double *weights)
{
    int support = 0;
    for (int i = 0; i < point_count; ++i) {
        const double *p = source + 3 * i;
        const double *match = primary + 3 * i;
        double best = squared_residual(p, match, pose);
        for (int j = 0; j < choices; ++j) {
            const double *alternate = other + 3 * (i * choices + j);
            double squared = squared_residual(p, alternate, pose);
            if (squared < best) {
                best = squared;
                match = alternate;
            }
        }
        memcpy(assigned + 3 * i, match, 3 * sizeof(double));
        int inlier = best <= cutoff;
        support += inlier;
        double confidence = match == primary + 3 * i ? 1.0 : 0.75;
        weights[i] = inlier ? confidence * fmax(0.05, 1.0 - best / cutoff) : 0.0;
    }
    return support;
}

/* The result stores the pose followed by its raw count, clipped cost, and ranking score. */
static void consider_pose(const double *source, const double *target, int point_count,
                          const double pose[12], double cutoff, int rank_mode, const int32_t *groups,
                          double best_pose[15])
{
    int support = 0;
    int distinct = 0;
    uint64_t seen[4] = {0, 0, 0, 0};
    double cost = 0.0;
    for (int i = 0; i < point_count; ++i) {
        const double *p = source + 3 * i;
        const double *q = target + 3 * i;
        double squared = squared_residual(p, q, pose);
        int inlier = squared <= cutoff;
        support += inlier;
        cost += inlier ? squared : cutoff;
        if (groups && inlier) {
            unsigned int group = (unsigned int)groups[i];
            if (group < 256) {
                uint64_t bit = UINT64_C(1) << (group % 64);
                distinct += (seen[group / 64] & bit) == 0;
                seen[group / 64] |= bit;
            }
        }
    }
    double rating = support;
    if (rank_mode == RANK_GROUPS) {
        rating += distinct;
    } else if (rank_mode != RANK_COUNT && cutoff > 0.0) {
        /* Sum of 1 - squared / cutoff for residuals inside the threshold. */
        double soft_support = fmax(0.0, point_count - cost / cutoff);
        rating = rank_mode == RANK_MSAC ? soft_support : support + soft_support;
    }
    if (rating > best_pose[14] || (rating == best_pose[14] && cost < best_pose[13])) {
        memcpy(best_pose, pose, 12 * sizeof(double));
        best_pose[12] = support;
        best_pose[13] = cost;
        best_pose[14] = rating;
    }
}

static void consider_triplet(const double *source, const double *target, int point_count,
                            const int32_t ids[3], double cutoff, int rank_mode, const int32_t *groups,
                            double best_pose[15], int *valid)
{
    if (ids[0] < 0 || ids[0] >= point_count || ids[1] < 0 || ids[1] >= point_count
        || ids[2] < 0 || ids[2] >= point_count) {
        return;
    }
    double pose[12];
    if (fit_triangle(source, target, ids, pose)) {
        ++*valid;
        consider_pose(source, target, point_count, pose, cutoff, rank_mode, groups, best_pose);
    }
}

static void reset_rank(double best_pose[15])
{
    best_pose[12] = -1.0;
    best_pose[13] = 0.0;
    best_pose[14] = -1.0;
}

/* Offline diagnostics can inspect every valid pose in proposal order. */
SHOMEI_EXPORT int shomei_fit_triplets(
    const double *source, const double *target, int point_count, const int32_t *triplets,
    int triplet_count, double *poses)
{
    int valid = 0;
    for (int i = 0; i < triplet_count; ++i) {
        const int32_t *ids = triplets + 3 * i;
        if (ids[0] < 0 || ids[0] >= point_count || ids[1] < 0 || ids[1] >= point_count
            || ids[2] < 0 || ids[2] >= point_count) {
            continue;
        }
        valid += fit_triangle(source, target, ids, poses + 12 * valid);
    }
    return valid;
}

SHOMEI_EXPORT int shomei_rank_triplets(
    const double *source, const double *target, int point_count, const int32_t *triplets,
    int triplet_count, double cutoff, int rank_mode, const int32_t *groups, double best_pose[15])
{
    int valid = 0;
    reset_rank(best_pose);
    for (int trial = 0; trial < triplet_count; ++trial) {
        consider_triplet(source, target, point_count, triplets + 3 * trial, cutoff, rank_mode, groups,
                         best_pose, &valid);
    }
    return valid;
}

SHOMEI_EXPORT int shomei_score_triplets(const double *source, const double *target, int point_count,
                                      const int32_t *triplets, int triplet_count, double cutoff,
                                      double best_pose[15])
{
    return shomei_rank_triplets(source, target, point_count, triplets, triplet_count, cutoff, RANK_COUNT,
                               NULL, best_pose);
}

SHOMEI_EXPORT void shomei_rank_poses(
    const double *source, const double *target, int point_count, const double *poses, int pose_count,
    double cutoff, int rank_mode, const int32_t *groups, double best_pose[15])
{
    reset_rank(best_pose);
    for (int i = 0; i < pose_count; ++i) {
        consider_pose(source, target, point_count, poses + 12 * i, cutoff, rank_mode, groups, best_pose);
    }
}

static int ranks_above(const double a[15], const double b[15])
{
    return a[14] > b[14] || (a[14] == b[14] && a[13] < b[13]);
}

static int similar_pose(const double a[12], const double b[12])
{
    double translation = 0.0, rotation = 0.0;
    for (int i = 9; i < 12; ++i) {
        double delta = a[i] - b[i];
        translation += delta * delta;
    }
    if (translation >= 0.04) {
        return 0;
    }
    for (int i = 0; i < 9; ++i) {
        double delta = a[i] - b[i];
        rotation += delta * delta;
    }
    return rotation < 0.10;
}

static void keep_ranked_finalist(const double candidate[15], double *finalists, int capacity,
                                 double *merits, double merit)
{
    int worst = 0, similar = -1;
    for (int i = 0; i < capacity; ++i) {
        double *other = finalists + 15 * i;
        double score = merits ? merits[i] : other[14];
        double *last = finalists + 15 * worst;
        double last_score = merits ? merits[worst] : last[14];
        if (last_score > score || (last_score == score && last[13] < other[13])) {
            worst = i;
        }
        if (other[14] >= 0.0 && similar_pose(other, candidate)) {
            if (!(merit > score || (merit == score && candidate[13] < other[13]))) {
                return;
            }
            similar = i;
        }
    }
    if (similar >= 0) {
        for (int i = 0; i < capacity; ++i) {
            double *other = finalists + 15 * i;
            if (other[14] >= 0.0 && similar_pose(other, candidate)) {
                reset_rank(other);
                if (merits) {
                    merits[i] = -1.0;
                }
            }
        }
    } else {
        double *other = finalists + 15 * worst;
        double score = merits ? merits[worst] : other[14];
        if (!(merit > score || (merit == score && candidate[13] < other[13]))) {
            return;
        }
        similar = worst;
    }
    memcpy(finalists + 15 * similar, candidate, 15 * sizeof(double));
    if (merits) {
        merits[similar] = merit;
    }
}

static void keep_finalist(const double candidate[15], double *finalists, int capacity)
{
    keep_ranked_finalist(candidate, finalists, capacity, NULL, candidate[14]);
}

typedef struct {
    const double *alternates;
    double *finalists;
    double *merits;
    int choices;
    int capacity;
} AlternateShortlist;

SHOMEI_EXPORT void shomei_shortlist_poses(
    const double *source, const double *target, int point_count, const double *poses,
    int pose_count, double cutoff, double *finalists, int capacity)
{
    for (int trial = 0; trial < pose_count; ++trial) {
        double candidate[15];
        reset_rank(candidate);
        consider_pose(source, target, point_count, poses + 12 * trial, cutoff, RANK_SOFT, NULL, candidate);
        keep_finalist(candidate, finalists, capacity);
    }
}

SHOMEI_EXPORT int shomei_shortlist_triplets(
    const double *source, const double *target, int point_count, const int32_t *triplets,
    int triplet_count, double cutoff, double *finalists, int capacity)
{
    int valid = 0;
    for (int trial = 0; trial < triplet_count; ++trial) {
        double candidate[15];
        int fitted = 0;
        reset_rank(candidate);
        consider_triplet(source, target, point_count, triplets + 3 * trial, cutoff, RANK_SOFT, NULL,
                         candidate, &fitted);
        valid += fitted;
        if (fitted) {
            keep_finalist(candidate, finalists, capacity);
        }
    }
    return valid;
}

static unsigned int grid_bucket(int32_t x, int32_t y, int32_t z, unsigned int mask)
{
    unsigned int key = (uint32_t)x * UINT32_C(73856093) ^ (uint32_t)y * UINT32_C(19349663)
        ^ (uint32_t)z * UINT32_C(83492791);
    return key & mask;
}

static int valid_cell(double cell)
{
    return cell >= INT32_MIN && cell < INT32_MAX;
}

SHOMEI_EXPORT void shomei_build_overlap_grid(const double *points, int count, double radius,
                                            int32_t *heads, int capacity, int32_t *links)
{
    double scale = 0.5 / radius;
    for (int i = 0; i < capacity; ++i) {
        heads[i] = -1;
    }
    for (int i = 0; i < count; ++i) {
        double x = floor(points[3 * i] * scale);
        double y = floor(points[3 * i + 1] * scale);
        double z = floor(points[3 * i + 2] * scale);
        if (valid_cell(x) && valid_cell(y) && valid_cell(z)) {
            unsigned int bucket = grid_bucket((int32_t)x, (int32_t)y, (int32_t)z, (unsigned int)capacity - 1);
            links[i] = heads[bucket];
            heads[bucket] = i;
        }
    }
}

static int has_neighbor(Vec3 query, const double *points, double radius, const int32_t *heads,
                        unsigned int mask, const int32_t *links)
{
    double low[3], high[3], scale = 0.5 / radius;
    for (int axis = 0; axis < 3; ++axis) {
        low[axis] = floor((query.v[axis] - radius) * scale);
        high[axis] = floor((query.v[axis] + radius) * scale);
        if (!valid_cell(low[axis]) || !valid_cell(high[axis])) {
            return 0;
        }
    }
    for (int32_t x = (int32_t)low[0]; x <= (int32_t)high[0]; ++x) {
        for (int32_t y = (int32_t)low[1]; y <= (int32_t)high[1]; ++y) {
            for (int32_t z = (int32_t)low[2]; z <= (int32_t)high[2]; ++z) {
                for (int i = heads[grid_bucket(x, y, z, mask)]; i >= 0; i = links[i]) {
                    Vec3 delta = sub(query, point(points, i));
                    if (dot(delta, delta) <= radius * radius) {
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

SHOMEI_EXPORT int shomei_overlap_hits(const double *validation, int count, const double pose[12],
                                    const double *target, double radius, const int32_t *heads,
                                    int capacity, const int32_t *links)
{
    int hits = 0;
    for (int i = 0; i < count; ++i) {
        Vec3 p = point(validation, i);
        Vec3 q;
        for (int j = 0; j < 3; ++j) {
            q.v[j] = dot(point(pose, j), p) + pose[9 + j];
        }
        hits += has_neighbor(q, target, radius, heads, (unsigned int)capacity - 1, links);
    }
    return hits;
}

static void ascending(int *a, int *b)
{
    if (*a > *b) {
        int temporary = *a;
        *a = *b;
        *b = temporary;
    }
}

/* Rank each unordered triple in a bitset of pool_size choose 3 entries. */
static size_t triple_key(int a, int b, int c)
{
    ascending(&a, &b);
    ascending(&b, &c);
    ascending(&a, &b);
    return (size_t)c * (c - 1) * (c - 2) / 6 + (size_t)b * (b - 1) / 2 + a;
}

static int draw_index(double u, int pool_size)
{
    if (!(u >= 0.0 && u <= 1.0)) {
        return -1;
    }
    int index = (int)(u * pool_size);
    return index < pool_size ? index : pool_size - 1;
}

static int conflicts_on_demand(const double *source, const double *target, int a, int b, double tolerance)
{
    Vec3 p = sub(point(source, a), point(source, b));
    Vec3 q = sub(point(target, a), point(target, b));
    double dp = sqrt(dot(p, p));
    double dq = sqrt(dot(q, q));
    double slack = 64 * DBL_EPSILON * fmax(1.0, fmax(dp, dq));
    return fabs(dp - dq) > tolerance + slack;
}

SHOMEI_EXPORT int shomei_score_draws(
    const double *source, const double *target, int point_count, const int32_t *pool, int pool_size,
    const uint8_t *conflicts, uint8_t *seen, const double *draws, int draw_count, int fit_limit,
    double epsilon, int rank_mode, double best_pose[15], int32_t progress[2],
    double *finalists, int capacity, const AlternateShortlist *alternate_shortlist)
{
    int valid = 0, fitted = 0, consumed = 0;
    double cutoff = epsilon * epsilon;
    double tolerance = 2 * epsilon;
    reset_rank(best_pose);
    double leader = -1.0;
    if (alternate_shortlist) {
        for (int i = 0; i < capacity; ++i) {
            leader = fmax(leader, finalists[15 * i + 14]);
        }
    }
    while (pool_size >= 3 && consumed < draw_count && fitted < fit_limit) {
        const double *draw = draws + 3 * consumed++;
        int a = draw_index(draw[0], pool_size);
        int b = draw_index(draw[1], pool_size);
        int c = draw_index(draw[2], pool_size);
        if (a < 0 || b < 0 || c < 0 || a == b || a == c || b == c) {
            continue;
        }
        int32_t ids[3] = {pool[a], pool[b], pool[c]};
        if (conflicts
            ? conflicts[a * pool_size + b] || conflicts[a * pool_size + c] || conflicts[b * pool_size + c]
            : conflicts_on_demand(source, target, ids[0], ids[1], tolerance)
                || conflicts_on_demand(source, target, ids[0], ids[2], tolerance)
                || conflicts_on_demand(source, target, ids[1], ids[2], tolerance)) {
            continue;
        }
        if (seen) {
            size_t key = triple_key(a, b, c);
            uint8_t mask = (uint8_t)(1U << (key % 8));
            if (seen[key / 8] & mask) {
                continue;
            }
            seen[key / 8] |= mask;
        }
        ++fitted;
        if (finalists) {
            double candidate[15];
            int fitted_pose = 0;
            reset_rank(candidate);
            consider_triplet(source, target, point_count, ids, cutoff, rank_mode, NULL, candidate, &fitted_pose);
            if (fitted_pose) {
                ++valid;
                keep_finalist(candidate, finalists, capacity);
                if (alternate_shortlist && candidate[14] >= 0.60 * leader) {
                    /* Every sixth correspondence supplies the provisional alternate-match score. */
                    double bonus = evidence_score(source, target, alternate_shortlist->alternates, point_count,
                                                  alternate_shortlist->choices, candidate, cutoff, 6);
                    keep_ranked_finalist(candidate, alternate_shortlist->finalists, alternate_shortlist->capacity,
                                         alternate_shortlist->merits, candidate[14] + 4.5 * bonus);
                    leader = fmax(leader, candidate[14]);
                }
                if (ranks_above(candidate, best_pose)) {
                    memcpy(best_pose, candidate, sizeof(candidate));
                }
            }
        } else {
            consider_triplet(source, target, point_count, ids, cutoff, rank_mode, NULL, best_pose, &valid);
        }
    }
    progress[0] = pool_size >= 3 ? consumed : draw_count;
    progress[1] = fitted;
    return valid;
}
